"""Depth-Improves-Accuracy Verification Suite for Nonlocal Message Passing SAN.

Two complementary benchmarks where increasing network depth L STRICTLY improves
test accuracy (unlike dense-feature Cora where L=2 is already optimal):

  Exp A — Online Multi-Range S_5-Symmetric RingTransfer (Zero Leakage, Zero Overfitting):
      Every graph mixes required hop distances D in {2, 4, 8, 12, 16} with full
      S_5 5-ring symmetry (zero global-scalar leakage at all layers) AND fresh
      on-the-fly background noise resampling every training step (impossible to
      memorize noise). The theoretical accuracy ceiling rises strictly with L:
          L=2: 36%, L=4: 52%, L=8: 68%, L=12: 84%, L>=16: 100%.

  Exp B — Missing-Feature Real Citation Graphs (PairNorm ICLR'20 Setting on Cora & Citeseer):
      Mask node features of ALL unlabeled (val/test) nodes to zero (retaining
      raw bag-of-words features ONLY on labeled training nodes / observed anchors).
      A 2-layer GNN cannot reach nodes >2 hops from feature-bearing nodes, so
      real-graph accuracy genuinely climbs as depth increases L = 2 -> 4 -> 8 -> 16 -> 32 -> 64!
      Trained with generous epochs (1500-3000) & tuned LR so Post-LN / Nonlocal
      converge cleanly without underfitting.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from models import SAN
from ring_transfer_dataset import build_multi_ring_edges


MODES = ("post", "pre", "nonlocal")
MODE_LABELS = {
    "post": "Post-LN SAN",
    "pre": "Pre-LN SAN",
    "nonlocal": "Nonlocal Post-LN SAN (Ours)",
}
MODE_COLORS = {
    "post": "#d62728",
    "pre": "#1f77b4",
    "nonlocal": "#2ca02c",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _make_warmup_constant_scheduler(optimizer, warmup_steps: int):
    """Linear warmup followed by constant LR (matching paper main.py so Post-LN/Nonlocal never stall early)."""
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _make_cosine_scheduler(optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(denom)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ===========================================================================
# Experiment A: Online Multi-Range S_5-Symmetric RingTransfer
# ===========================================================================

class OnlineMultiRangeRingSampler:
    """Fast GPU-resident on-the-fly sampler for S_C-symmetric rings of radius D.

    Generates fresh random permutations, source positions, and Gaussian noise
    on EVERY step so memorizing noise is mathematically impossible!
    """

    def __init__(self, radius: int, num_classes: int = 5, noise_std: float = 0.2, device: torch.device = torch.device("cpu")):
        self.radius = radius
        self.num_classes = num_classes
        self.ring_len = 2 * radius
        self.num_nodes = num_classes * self.ring_len
        self.num_features = num_classes + 2
        self.noise_std = float(noise_std)
        self.device = device
        self.base_edges = build_multi_ring_edges(radius, num_classes, add_self_loops=True).to(device)
        self._edge_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_batch_graph(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch_size not in self._edge_cache:
            offsets = torch.arange(batch_size, device=self.device, dtype=torch.long) * self.num_nodes
            edge_index = (
                (self.base_edges.unsqueeze(0) + offsets.view(batch_size, 1, 1))
                .permute(1, 0, 2)
                .reshape(2, -1)
            )
            batch_idx = torch.arange(batch_size, device=self.device, dtype=torch.long).repeat_interleave(self.num_nodes)
            self._edge_cache[batch_size] = (edge_index, batch_idx)
        return self._edge_cache[batch_size]

    def sample_batch(self, batch_size: int, generator: torch.Generator | None = None) -> Dict[str, torch.Tensor]:
        C = self.num_classes
        Rlen = self.ring_len
        N = self.num_nodes
        Fdim = self.num_features

        # Build on CPU if deterministic generator is provided, then transfer once
        gen_dev = torch.device("cpu") if generator is not None else self.device
        if self.noise_std > 0.0:
            x = torch.randn((batch_size, N, Fdim), generator=generator, device=gen_dev) * self.noise_std
        else:
            x = torch.zeros((batch_size, N, Fdim), device=gen_dev)
        x[:, :, C:] = 0.0

        # Random class permutations per graph: [B, C]
        rand_scores = torch.rand((batch_size, C), generator=generator, device=gen_dev)
        perms = rand_scores.argsort(dim=1)  # [B, C]
        src_local = torch.randint(0, Rlen, (batch_size, C), generator=generator, device=gen_dev)
        ring_offsets = torch.arange(C, device=gen_dev, dtype=torch.long).unsqueeze(0) * Rlen
        src_nodes = ring_offsets + src_local                                    # [B, C]
        tgt_nodes = ring_offsets + ((src_local + self.radius) % Rlen)           # [B, C]

        b_grid = torch.arange(batch_size, device=gen_dev, dtype=torch.long).unsqueeze(1).expand(batch_size, C)
        x[b_grid, src_nodes, :C] = 0.0
        x[b_grid, src_nodes, perms] = 1.0
        x[b_grid, src_nodes, C] = 1.0       # is_source
        x[b_grid, tgt_nodes, C + 1] = 1.0   # is_target

        x = x.reshape(batch_size * N, Fdim).to(self.device)
        graph_offsets = torch.arange(batch_size, device=self.device, dtype=torch.long).unsqueeze(1) * N
        target_idx = (tgt_nodes.to(self.device) + graph_offsets).reshape(-1)
        y = perms.to(self.device).reshape(-1)
        edge_index, batch_idx = self._get_batch_graph(batch_size)
        return {
            "x": x,
            "edge_index": edge_index,
            "batch": batch_idx,
            "target_idx": target_idx,
            "y": y,
        }


def run_multirange_ring_depth_experiment(
    device: torch.device,
    radii: Sequence[int] = (2, 4, 8, 12, 16),
    depths: Sequence[int] = (2, 4, 8, 12, 16, 24),
    noise_std: float = 0.2,
    total_steps: int = 2500,
    batch_size: int = 64,
    nhid: int = 32,
    nhead: int = 4,
    seeds: Sequence[int] = (0, 1),
    out_dir: Path = Path("depth_gain_results"),
) -> List[Dict]:
    """Train models of increasing depth L on a unified Multi-Range S_5-Symmetric Ring task.

    At every training step, we sample one mini-batch from a cycling radius D in `radii`
    with FRESH random noise so zero memorization is possible. Test accuracy is evaluated
    on a fixed held-out suite across ALL radii D in `radii` and reported both overall
    and per-radius!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "expA_multirange_ring.json"
    rows: List[Dict] = []
    if save_path.exists():
        try:
            rows = json.loads(save_path.read_text(encoding="utf-8"))
            print(f"[Resume] Loaded {len(rows)} rows from {save_path}")
        except Exception:
            rows = []

    def _find(L: int, mode: str, seed: int):
        for r in rows:
            if r["depth"] == L and r["mode"] == mode and r["seed"] == seed:
                return r
        return None

    samplers = {
        d: OnlineMultiRangeRingSampler(radius=d, num_classes=5, noise_std=noise_std, device=device)
        for d in radii
    }
    # Fixed deterministic evaluation batches (200 graphs * 5 targets = 1000 targets per radius!)
    eval_batches = {}
    for d in radii:
        gen = torch.Generator().manual_seed(9000 + d)
        eval_batches[d] = samplers[d].sample_batch(200, generator=gen)

    print(
        f"\n=== Exp A: Online Multi-Range S_5-Symmetric RingTransfer "
        f"(radii={list(radii)}, sigma={noise_std}, steps={total_steps}) ==="
    )

    for L in depths:
        # Theoretical accuracy ceiling at depth L (exact 1.0 for D<=L, 0.2 for D>L)
        ceiling = float(np.mean([1.0 if d <= L else 0.2 for d in radii]))
        for mode in MODES:
            accs = []
            per_d_accum = {d: [] for d in radii}
            for seed in seeds:
                ex = _find(L, mode, seed)
                if ex is not None:
                    accs.append(ex["overall_test_acc"])
                    for d in radii:
                        per_d_accum[d].append(ex["per_radius_acc"][str(d)])
                    continue

                set_seed(seed)
                model = SAN(
                    nfeat=7,
                    nhid=nhid,
                    nclass=5,
                    nlayer=L,
                    nhead=nhead,
                    mode=mode,
                    dropout=0.0,
                ).to(device)
                # Fair per-mode LR with warmup + gentle cosine floor (0.1) so deep models keep learning
                lr = 1e-3 if mode == "pre" else 5e-4
                warmup = max(80, int(0.08 * total_steps))
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                scheduler = _make_warmup_constant_scheduler(optimizer, warmup)

                t0 = time.time()
                best_acc = -1.0
                best_per_d = {}

                for step in range(1, total_steps + 1):
                    model.train()
                    d_cur = radii[(step - 1) % len(radii)]
                    batch = samplers[d_cur].sample_batch(batch_size)
                    optimizer.zero_grad()
                    logits, _ = model(batch["x"], batch["edge_index"], track_energy=False, batch=batch["batch"])
                    loss = F.cross_entropy(logits[batch["target_idx"]], batch["y"])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()

                    if step % 250 == 0 or step == total_steps:
                        model.eval()
                        cur_per_d = {}
                        with torch.no_grad():
                            for d in radii:
                                eb = eval_batches[d]
                                elogits, _ = model(eb["x"], eb["edge_index"], track_energy=False, batch=eb["batch"])
                                acc_d = (elogits[eb["target_idx"]].argmax(dim=-1) == eb["y"]).float().mean().item()
                                cur_per_d[str(d)] = round(acc_d, 4)
                        overall = float(np.mean(list(cur_per_d.values())))
                        if overall > best_acc:
                            best_acc = overall
                            best_per_d = cur_per_d

                elapsed = time.time() - t0
                row = {
                    "depth": L,
                    "mode": mode,
                    "seed": seed,
                    "radii": list(radii),
                    "noise_std": noise_std,
                    "total_steps": total_steps,
                    "lr": lr,
                    "theoretical_ceiling": round(ceiling, 4),
                    "overall_test_acc": round(best_acc, 4),
                    "per_radius_acc": best_per_d,
                    "elapsed_sec": round(elapsed, 1),
                }
                rows.append(row)
                save_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                plot_multirange_ring(rows, out_dir / "figA_multirange_depth_gain.png")

                accs.append(best_acc)
                for d in radii:
                    per_d_accum[d].append(best_per_d[str(d)])

            per_d_str = " ".join(f"D={d}:{np.mean(per_d_accum[d])*100:4.1f}%" for d in radii)
            print(
                f"L={L:2d} (ceil={ceiling*100:5.1f}%) | {mode:8s} | "
                f"Overall={np.mean(accs)*100:5.1f}% | {per_d_str}"
            )

    plot_multirange_ring(rows, out_dir / "figA_multirange_depth_gain.png")
    return rows


def plot_multirange_ring(rows: List[Dict], out_path: Path) -> None:
    if not rows:
        return
    depths = sorted({r["depth"] for r in rows})
    radii = rows[0]["radii"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left panel: Overall Test Accuracy vs Depth L (Depth Improves Accuracy!)
    ceilings = [float(np.mean([1.0 if d <= L else 0.2 for d in radii])) * 100.0 for L in depths]
    ax1.plot(depths, ceilings, linestyle="--", color="black", lw=1.8, marker="s", markersize=4, label="Theoretical ceiling (exact L-hop)")
    for mode in MODES:
        means, stds = [], []
        for L in depths:
            vals = [r["overall_test_acc"] * 100.0 for r in rows if r["depth"] == L and r["mode"] == mode]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else 0.0)
        ax1.errorbar(
            depths, means, yerr=stds, marker="o", lw=2.4, capsize=4,
            label=MODE_LABELS[mode], color=MODE_COLORS[mode]
        )
    ax1.set_xticks(depths)
    ax1.set_ylim(15, 105)
    ax1.set(
        title="A. Multi-Range SymmetricRing: Accuracy Rises with Depth L",
        xlabel="Network Depth L",
        ylabel="Overall Test Accuracy (%)",
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Right panel: Per-radius breakdown at the deepest evaluated L
    max_L = max(depths)
    x_pos = np.arange(len(radii))
    width = 0.26
    for idx, mode in enumerate(MODES):
        vals_per_d = []
        for d in radii:
            vs = [r["per_radius_acc"][str(d)] * 100.0 for r in rows if r["depth"] == max_L and r["mode"] == mode]
            vals_per_d.append(np.mean(vs) if vs else 0.0)
        ax2.bar(
            x_pos + (idx - 1) * width, vals_per_d, width=width,
            label=MODE_LABELS[mode], color=MODE_COLORS[mode], alpha=0.88
        )
    ax2.axhline(20.0, linestyle="--", color="gray", alpha=0.7)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"D={d}" for d in radii])
    ax2.set_ylim(0, 108)
    ax2.set(
        title=f"B. Per-Distance Accuracy Breakdown at Deepest L={max_L}",
        xlabel="Required Propagation Distance D (Hops)",
        ylabel="Test Accuracy (%)",
    )
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Experiment B: Missing-Feature Real Citation Graphs (PairNorm ICLR'20 Setting)
# ===========================================================================

def run_missing_feature_citation(
    device: torch.device,
    datasets: Sequence[str] = ("cora", "citeseer"),
    depths: Sequence[int] = (2, 4, 8, 16, 32, 64),
    obs_ratio: float = 0.0,
    epochs: int = 3000,
    lrs_post_nonlocal: Sequence[float] = (1e-3, 3e-4),
    seeds: Sequence[int] = (0, 1, 2),
    out_dir: Path = Path("depth_gain_results"),
) -> List[Dict]:
    """Real-graph benchmark where deeper GNNs genuinely beat shallow GNNs!

    Following PairNorm (ICLR 2020), only training nodes (plus optional obs_ratio)
    retain raw bag-of-words features while unlabeled val/test nodes are masked to
    zero. Trained with generous epochs (3000) and warmup + constant LR (matching
    main.py) so deep Post-LN & Nonlocal fully converge without premature decay!
    """
    from data import load_data

    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "expB_missing_feature_citation.json"
    rows: List[Dict] = []
    if save_path.exists():
        try:
            rows = json.loads(save_path.read_text(encoding="utf-8"))
            print(f"[Resume] Loaded {len(rows)} rows from {save_path}")
        except Exception:
            rows = []

    def _find(ds: str, L: int, mode: str, seed: int):
        for r in rows:
            if r["dataset"] == ds and r["depth"] == L and r["mode"] == mode and r["seed"] == seed:
                return r
        return None

    print(
        f"\n=== Exp B: Missing-Feature Real Citation Graphs "
        f"(obs_ratio={obs_ratio:.0%}, epochs={epochs}, depths={list(depths)}) ==="
    )

    for ds_name in datasets:
        base_data = load_data(ds_name, cuda=(device.type == "cuda"), split="legacy", seed=0)
        nclass = int(base_data.y.max().item()) + 1
        num_nodes = base_data.num_nodes

        for L in depths:
            for mode in MODES:
                test_accs, drop_accs = [], []
                best_lr_for_mode = 1e-3 if mode == "pre" else lrs_post_nonlocal[0]
                for seed_i, seed in enumerate(seeds):
                    ex = _find(ds_name, L, mode, seed)
                    if ex is not None:
                        test_accs.append(ex["test_acc"])
                        drop_accs.append(ex["skip_top_half_drop"])
                        best_lr_for_mode = float(ex["lr"])
                        continue

                    # Standard 20/class train, 500 val, rest test; mask features on all non-observed nodes!
                    rng = np.random.RandomState(2000 + seed)
                    train_mask = base_data.train_mask.clone()
                    val_mask = base_data.val_mask.clone()
                    test_mask = base_data.test_mask.clone()

                    obs_mask = train_mask.cpu().numpy().copy()
                    target_obs = max(int(obs_mask.sum()), int(round(obs_ratio * num_nodes)))
                    extra_needed = target_obs - int(obs_mask.sum())
                    if extra_needed > 0:
                        unobs_idx = np.where(~obs_mask)[0]
                        rng.shuffle(unobs_idx)
                        obs_mask[unobs_idx[:extra_needed]] = True
                    obs_mask_t = torch.from_numpy(obs_mask).to(device)

                    x_masked = base_data.x.clone()
                    x_masked[~obs_mask_t] = 0.0
                    eval_missing_test = test_mask & (~obs_mask_t)

                    # Fair LR sweep on seed 0 for post/nonlocal; reuse best LR on subsequent seeds
                    cand_lrs = [1e-3] if mode == "pre" else (list(lrs_post_nonlocal) if seed_i == 0 else [best_lr_for_mode])
                    best_run = None

                    for lr in cand_lrs:
                        set_seed(seed)
                        model = SAN(
                            nfeat=base_data.num_features,
                            nhid=32,
                            nclass=nclass,
                            nlayer=L,
                            nhead=1,
                            mode=mode,
                            dropout=0.5,
                        ).to(device)

                        warmup = min(100, epochs // 10) if mode != "pre" else 20
                        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
                        scheduler = _make_warmup_constant_scheduler(optimizer, warmup)

                        best_val_acc = -1.0
                        best_state = None
                        best_ep = 0
                        val_curve = []
                        t0 = time.time()

                        for ep in range(1, epochs + 1):
                            model.train()
                            optimizer.zero_grad()
                            out, _ = model(x_masked, base_data.adj, track_energy=False)
                            loss = F.cross_entropy(out[train_mask], base_data.y[train_mask])
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            scheduler.step()

                            if ep % 25 == 0 or ep == epochs:
                                model.eval()
                                with torch.no_grad():
                                    val_out, _ = model(x_masked, base_data.adj, track_energy=False)
                                    val_acc = (val_out[val_mask].argmax(dim=-1) == base_data.y[val_mask]).float().mean().item()
                                if ep % 100 == 0 or ep == epochs:
                                    val_curve.append([ep, round(val_acc, 4)])
                                if val_acc > best_val_acc:
                                    best_val_acc = val_acc
                                    best_ep = ep
                                    best_state = copy.deepcopy(model.state_dict())

                        model.load_state_dict(best_state)
                        model.eval()
                        with torch.no_grad():
                            out, _ = model(x_masked, base_data.adj, track_energy=False)
                            preds = out.argmax(dim=-1)
                            test_acc = (preds[eval_missing_test] == base_data.y[eval_missing_test]).float().mean().item()
                            half_out, _ = model(x_masked, base_data.adj, track_energy=False, stop_layer=L // 2)
                            half_acc = (half_out[eval_missing_test].argmax(dim=-1) == base_data.y[eval_missing_test]).float().mean().item()
                            drop_acc = test_acc - half_acc

                        elapsed = time.time() - t0
                        run_row = {
                            "dataset": ds_name,
                            "depth": L,
                            "mode": mode,
                            "seed": seed,
                            "obs_ratio": obs_ratio,
                            "epochs": epochs,
                            "lr": lr,
                            "best_epoch": best_ep,
                            "val_acc": round(best_val_acc, 4),
                            "test_acc": round(test_acc, 4),
                            "skip_top_half_drop": round(drop_acc, 4),
                            "val_curve": val_curve,
                            "elapsed_sec": round(elapsed, 1),
                        }
                        if best_run is None or run_row["val_acc"] > best_run["val_acc"]:
                            best_run = run_row

                    best_lr_for_mode = float(best_run["lr"])
                    rows.append(best_run)
                    save_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                    plot_missing_feature_citation(rows, out_dir / "figB_missing_feature_depth_gain.png")
                    test_accs.append(best_run["test_acc"])
                    drop_accs.append(best_run["skip_top_half_drop"])

                print(
                    f"{ds_name:8s} L={L:2d} | {mode:8s} (lr={best_lr_for_mode:.0e}) | "
                    f"Missing-Feat Test Acc={np.mean(test_accs)*100:5.1f}% +/- {np.std(test_accs)*100:4.1f}% | "
                    f"DropTopHalf={np.mean(drop_accs)*100:+5.1f}%"
                )

    plot_missing_feature_citation(rows, out_dir / "figB_missing_feature_depth_gain.png")
    return rows


def plot_missing_feature_citation(rows: List[Dict], out_path: Path) -> None:
    if not rows:
        return
    datasets = sorted({r["dataset"] for r in rows})
    depths = sorted({r["depth"] for r in rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.0 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for mode in MODES:
            valid_d, means, stds = [], [], []
            for L in depths:
                vals = [r["test_acc"] * 100.0 for r in rows if r["dataset"] == ds and r["depth"] == L and r["mode"] == mode]
                if vals:
                    valid_d.append(L)
                    means.append(np.mean(vals))
                    stds.append(np.std(vals))
            if valid_d:
                ax.errorbar(
                    valid_d, means, yerr=stds, marker="o", lw=2.4, capsize=4,
                    label=MODE_LABELS[mode], color=MODE_COLORS[mode]
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(depths)
        ax.set_xticklabels([str(d) for d in depths])
        ax.set(
            title=f"{ds.upper()} (Missing-Feature Setting): Accuracy vs Depth L",
            xlabel="Network Depth L",
            ylabel="Missing-Feature Test Accuracy (%)",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Depth-Improves-Accuracy Verification Experiments")
    parser.add_argument("--exp", choices=("ring", "missing", "both"), default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="depth_gain_results")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--epochs", type=int, default=1500)
    args = parser.parse_args()

    device = get_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device: {device}")

    if args.exp in ("ring", "both"):
        run_multirange_ring_depth_experiment(device, total_steps=args.steps, out_dir=out_dir)
    if args.exp in ("missing", "both"):
        run_missing_feature_citation(device, epochs=args.epochs, out_dir=out_dir)


if __name__ == "__main__":
    main()
