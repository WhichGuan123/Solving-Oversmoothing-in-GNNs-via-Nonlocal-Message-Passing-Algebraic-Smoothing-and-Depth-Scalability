"""Experimental verification suite proving deep layers of Nonlocal SAN are genuinely useful.

Suites:
  0. Unit tests: per-graph batch invariance + RingTransfer no-leakage check (L < D).
  1. RingTransfer long-range propagation benchmark (pilot + multi-seed radius scaling).
  2. Deep-layer mechanistic diagnostics (Curse-of-Depth update ratio, norm growth,
     layerwise linear probe, zero-retraining deep-layer drop, energy & gradient flow).
  3. Real-graph sparse-label distant-node benchmark on Cora & Citeseer (accuracy
     stratified by shortest-path distance d(v, V_train) across L in {2..64}).
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import LaplacianEnergy
from models import SAN
from ring_transfer_dataset import (
    RingTransferDataset,
    SymmetricRingTransferDataset,
    build_multi_ring_sparse_adj,
    build_ring_loaders,
    make_ring_collate,
)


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


def build_san(
    nfeat: int,
    nhid: int,
    nclass: int,
    nlayer: int,
    nhead: int,
    mode: str,
    dropout: float,
    device: torch.device,
) -> SAN:
    return SAN(
        nfeat=nfeat,
        nhid=nhid,
        nclass=nclass,
        nlayer=nlayer,
        nhead=nhead,
        mode=mode,
        dropout=dropout,
    ).to(device)


# ---------------------------------------------------------------------------
# Suite 0: Mandatory Unit Tests (Batch Invariance & No-Leakage L < D)
# ---------------------------------------------------------------------------

@torch.no_grad()
def test_per_graph_batch_invariance(device: torch.device) -> Dict[str, float]:
    """Verify batched multi-graph forward matches isolated single-graph forward."""
    set_seed(0)
    ds = RingTransferDataset(radius=16, num_samples=4, num_classes=5, noise_std=0.3, seed=7)
    collate = make_ring_collate(ds.num_nodes, ds.base_edges)
    batch_dict = collate([ds[i] for i in range(4)])

    max_diffs: Dict[str, float] = {}
    for mode in MODES:
        set_seed(123)
        model = build_san(
            nfeat=ds.num_features,
            nhid=32,
            nclass=5,
            nlayer=8,
            nhead=4,
            mode=mode,
            dropout=0.0,
            device=device,
        )
        model.eval()
        bx = batch_dict["x"].to(device)
        bedge = batch_dict["edge_index"].to(device)
        bbatch = batch_dict["batch"].to(device)
        batched_out, _ = model(bx, bedge, track_energy=False, batch=bbatch)

        worst = 0.0
        for i in range(4):
            sx = ds.x[i].to(device)
            sedge = ds.base_edges.to(device)
            solo_out, _ = model(sx, sedge, track_energy=False, batch=None)
            chunk = batched_out[i * ds.num_nodes : (i + 1) * ds.num_nodes]
            diff = (chunk - solo_out).abs().max().item()
            worst = max(worst, diff)
        max_diffs[mode] = worst
        assert worst < 1e-4, f"Per-graph invariance failed for {mode}: diff={worst}"
    return max_diffs


def _make_scheduler(optimizer, lr: float, epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        denom = max(1, epochs - warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(denom)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def eval_ring(model: SAN, loader, device: torch.device, stop_layer: Optional[int] = None) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for batch in loader:
        x = batch["x"].to(device)
        edge_index = batch["edge_index"].to(device)
        b_idx = batch["batch"].to(device)
        target_idx = batch["target_idx"].to(device)
        y = batch["y"].to(device)
        logits, _ = model(x, edge_index, track_energy=False, batch=b_idx, stop_layer=stop_layer)
        t_logits = logits[target_idx]
        loss = F.cross_entropy(t_logits, y, reduction="sum")
        total_loss += loss.item()
        total_correct += (t_logits.argmax(dim=-1) == y).sum().item()
        total_count += y.numel()
    return total_loss / total_count, total_correct / total_count


def train_ring_model(
    mode: str,
    radius: int,
    nlayer: int,
    noise_std: float,
    lr: float,
    epochs: int = 200,
    batch_size: int = 64,
    nhid: int = 32,
    nhead: int = 4,
    wd: float = 5e-4,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
    train_size: int = 2000,
    val_size: int = 500,
    test_size: int = 500,
    symmetric: bool = True,
    return_model: bool = False,
) -> Dict:
    train_loader, val_loader, test_loader, nfeat, nclass = build_ring_loaders(
        radius=radius,
        noise_std=noise_std,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        batch_size=batch_size,
        data_seed=1234,
        symmetric=symmetric,
    )
    set_seed(seed)
    model = build_san(
        nfeat=nfeat,
        nhid=nhid,
        nclass=nclass,
        nlayer=nlayer,
        nhead=nhead,
        mode=mode,
        dropout=0.0,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup = max(1, int(0.1 * epochs)) if mode != "pre" else max(1, int(0.05 * epochs))
    scheduler = _make_scheduler(optimizer, lr, epochs, warmup)

    best_val_acc = -1.0
    best_state = None
    best_epoch = 0
    last_train_acc = 0.0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        correct, count = 0, 0
        for batch in train_loader:
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            b_idx = batch["batch"].to(device)
            target_idx = batch["target_idx"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad()
            logits, _ = model(x, edge_index, track_energy=False, batch=b_idx)
            t_logits = logits[target_idx]
            loss = F.cross_entropy(t_logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            correct += (t_logits.argmax(dim=-1) == y).sum().item()
            count += y.numel()
        scheduler.step()
        last_train_acc = correct / count

        if epoch % 5 == 0 or epoch == epochs:
            _, val_acc = eval_ring(model, val_loader, device)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    _, final_train_acc = eval_ring(model, train_loader, device)
    _, final_val_acc = eval_ring(model, val_loader, device)
    _, final_test_acc = eval_ring(model, test_loader, device)
    elapsed = time.time() - t0

    result = {
        "mode": mode,
        "radius": radius,
        "nlayer": nlayer,
        "noise_std": noise_std,
        "lr": lr,
        "epochs": epochs,
        "seed": seed,
        "train_acc": round(final_train_acc, 4),
        "val_acc": round(final_val_acc, 4),
        "test_acc": round(final_test_acc, 4),
        "last_train_acc": round(last_train_acc, 4),
        "best_epoch": best_epoch,
        "elapsed_sec": round(elapsed, 2),
    }
    if return_model:
        result["model"] = model
        result["loaders"] = (train_loader, val_loader, test_loader)
    return result


def run_unit_tests(device: torch.device, epochs: int = 30, nhead: int = 4) -> Dict:
    """Suite 0: per-graph invariance + SymmetricRingTransfer no-leakage check (D=16, L=8 < D)."""
    print("\n=== Suite 0: Mandatory Unit Tests (Leakage-Proof SymmetricRingTransfer) ===")
    diffs = test_per_graph_batch_invariance(device)
    print(f"[PASS] Per-graph batch invariance max abs diff: {diffs}")

    leakage = {}
    for mode in MODES:
        res = train_ring_model(
            mode=mode,
            radius=16,
            nlayer=8,
            noise_std=0.0,
            lr=1e-3,
            epochs=epochs,
            nhead=nhead,
            seed=0,
            device=device,
            symmetric=True,
        )
        leakage[mode] = res
        ok = abs(res["test_acc"] - 0.20) <= 0.05 and abs(res["train_acc"] - 0.20) <= 0.05
        flag = "PASS" if ok else "FAIL"
        print(
            f"[{flag}] No-leakage SymmetricRingTransfer D=16, L=8 ({mode:8s}): "
            f"train={res['train_acc']:.3f} val={res['val_acc']:.3f} test={res['test_acc']:.3f} "
            f"({res['elapsed_sec']:.1f}s)"
        )
    return {"batch_invariance": diffs, "no_leakage_symmetric_D16_L8": leakage}


# ---------------------------------------------------------------------------
# Suite 1: RingTransfer Long-Range Scaling (Pilot + Multi-Seed Full)
# ---------------------------------------------------------------------------

def run_ring_benchmark(
    device: torch.device,
    configs: Sequence[Tuple[int, int]],
    noise_stds: Sequence[float],
    lrs: Sequence[float],
    seeds: Sequence[int],
    epochs: int = 120,
    nhead: int = 4,
    batch_size: int = 128,
    train_size: int = 600,
    val_size: int = 200,
    test_size: int = 200,
    out_dir: Path = Path("deep_verify_results"),
) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "suite1_ring_results.json"

    # Automatic resume from Google Drive / local disk if interrupted earlier
    all_rows: List[Dict] = []
    if save_path.exists():
        try:
            all_rows = json.loads(save_path.read_text(encoding="utf-8"))
            print(f"[Resume] Loaded {len(all_rows)} completed rows from {save_path}")
        except Exception:
            all_rows = []

    def _find_existing(radius: int, nlayer: int, sigma: float, mode: str, seed: int):
        for r in all_rows:
            if (
                r.get("radius") == radius
                and r.get("nlayer") == nlayer
                and abs(float(r.get("noise_std", -1)) - float(sigma)) < 1e-9
                and r.get("mode") == mode
                and r.get("seed") == seed
            ):
                return r
        return None

    def _flush():
        save_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
        if all_rows:
            try:
                plot_ring_results(all_rows, out_dir / "fig1_ring_scaling.png")
            except Exception as e:
                print(f"[Warn] Incremental plot skipped: {e}")

    print("\n=== Suite 1: SymmetricRingTransfer Long-Range Propagation Benchmark ===")
    for radius, nlayer in configs:
        for sigma in noise_stds:
            # Fair LR selection on seed 0 (reusing seed 0 run — zero duplicate training!)
            for mode in MODES:
                existing_s0 = _find_existing(radius, nlayer, sigma, mode, seeds[0])
                if existing_s0 is not None:
                    best_row_s0 = existing_s0
                    best_lr = float(existing_s0["lr"])
                    print(
                        f"[Skip/Resume] D={radius:2d} L={nlayer:2d} sigma={sigma:.1f} | {mode:8s} "
                        f"seed={seeds[0]} -> Test Acc = {best_row_s0['test_acc']*100:.2f}%"
                    )
                else:
                    best_row_s0 = None
                    for lr in lrs:
                        r = train_ring_model(
                            mode=mode,
                            radius=radius,
                            nlayer=nlayer,
                            noise_std=sigma,
                            lr=lr,
                            epochs=epochs,
                            batch_size=batch_size,
                            nhead=nhead,
                            seed=seeds[0],
                            device=device,
                            train_size=train_size,
                            val_size=val_size,
                            test_size=test_size,
                        )
                        if best_row_s0 is None or r["val_acc"] > best_row_s0["val_acc"]:
                            best_row_s0 = r
                    best_lr = float(best_row_s0["lr"])
                    all_rows.append(best_row_s0)
                    _flush()

                accs = [best_row_s0["test_acc"]]
                for s in seeds[1:]:
                    ex = _find_existing(radius, nlayer, sigma, mode, s)
                    if ex is not None:
                        accs.append(ex["test_acc"])
                        continue
                    r = train_ring_model(
                        mode=mode,
                        radius=radius,
                        nlayer=nlayer,
                        noise_std=sigma,
                        lr=best_lr,
                        epochs=epochs,
                        batch_size=batch_size,
                        nhead=nhead,
                        seed=s,
                        device=device,
                        train_size=train_size,
                        val_size=val_size,
                        test_size=test_size,
                    )
                    all_rows.append(r)
                    accs.append(r["test_acc"])
                    _flush()

                print(
                    f"D={radius:2d} L={nlayer:2d} sigma={sigma:.1f} | {mode:8s} (lr={best_lr:.0e}) -> "
                    f"Test Acc = {np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}%"
                )

    _flush()
    return all_rows


def plot_ring_results(rows: List[Dict], out_path: Path) -> None:
    sigmas = sorted({r["noise_std"] for r in rows})
    radii = sorted({r["radius"] for r in rows})
    fig, axes = plt.subplots(1, len(sigmas), figsize=(5.2 * len(sigmas), 4.2), squeeze=False)
    for ax, sigma in zip(axes[0], sigmas):
        for mode in MODES:
            means, stds = [], []
            for d in radii:
                vals = [r["test_acc"] * 100.0 for r in rows if r["noise_std"] == sigma and r["radius"] == d and r["mode"] == mode]
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if vals else 0.0)
            ax.errorbar(
                radii,
                means,
                yerr=stds,
                marker="o",
                linewidth=2.2,
                capsize=4,
                label=MODE_LABELS[mode],
                color=MODE_COLORS[mode],
            )
        ax.axhline(20.0, linestyle="--", color="gray", alpha=0.7, label="Random chance (20%)")
        ax.set_title(f"RingTransfer (noise $\\sigma={sigma}$)")
        ax.set_xlabel("Ring Radius $D$ (Required Hops)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim(10, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Suite 2: Deep-Layer Activity & Curse-of-Depth Mechanistic Diagnostics
# ---------------------------------------------------------------------------

def _ridge_linear_probe(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, num_classes: int, reg: float = 1e-2
) -> float:
    """Scale-invariant closed-form ridge linear probe on frozen layer representations."""
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_train - mean) / std
    X_te = (X_test - mean) / std
    N, D = X_tr.shape
    Xb_tr = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float32)], axis=1)
    Xb_te = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
    Y_oh = np.eye(num_classes, dtype=np.float32)[y_train]
    A = Xb_tr.T @ Xb_tr + reg * np.eye(D + 1, dtype=np.float32)
    W = np.linalg.solve(A, Xb_tr.T @ Y_oh)
    preds = (Xb_te @ W).argmax(axis=1)
    return float((preds == y_test).mean())


def diagnose_ring_model(
    model: SAN,
    train_loader,
    test_loader,
    radius: int,
    device: torch.device,
    num_rings: int = 5,
) -> Dict:
    """Compute layerwise update ratio, norm growth, probe acc, skip-top-k, energy, grad norm."""
    model.eval()
    nlayer = len(model.blocks)
    num_nodes = num_rings * 2 * radius
    adj_single = build_multi_ring_sparse_adj(radius, num_rings=num_rings).to(device)

    # 1) Hidden representations on train & test target nodes + update ratios & norms
    def collect_hiddens(loader):
        per_layer_feats = [[] for _ in range(nlayer + 1)]
        ys = []
        update_sums = np.zeros(nlayer, dtype=np.float64)
        norm_sums = np.zeros(nlayer + 1, dtype=np.float64)
        energy_sums = np.zeros(nlayer + 1, dtype=np.float64)
        nbatches = 0
        with torch.no_grad():
            for batch in loader:
                x = batch["x"].to(device)
                edge_index = batch["edge_index"].to(device)
                b_idx = batch["batch"].to(device)
                target_idx = batch["target_idx"].to(device)
                y = batch["y"]
                _, _, hiddens = model(x, edge_index, track_energy=False, batch=b_idx, return_hidden=True)
                for l_idx, h in enumerate(hiddens):
                    per_layer_feats[l_idx].append(h[target_idx].cpu().numpy())
                    norm_sums[l_idx] += h.pow(2).mean().sqrt().item()
                    # Per-graph Laplacian energy using single-graph adjacency on first graph of batch
                    h0 = h[:num_nodes]
                    energy_sums[l_idx] += LaplacianEnergy(h0, adj_single).item()
                for l_idx in range(nlayer):
                    diff = (hiddens[l_idx + 1] - hiddens[l_idx]).norm().item()
                    base = hiddens[l_idx].norm().item() + 1e-12
                    update_sums[l_idx] += diff / base
                ys.append(y.numpy())
                nbatches += 1
        feats = [np.concatenate(chunks, axis=0) for chunks in per_layer_feats]
        labels = np.concatenate(ys, axis=0)
        return feats, labels, update_sums / nbatches, norm_sums / nbatches, energy_sums / nbatches

    tr_feats, tr_y, _, _, _ = collect_hiddens(train_loader)
    te_feats, te_y, update_ratio, rms_norm, lap_energy = collect_hiddens(test_loader)

    # 2) Layerwise linear probe accuracy
    probe_acc = [
        _ridge_linear_probe(tr_feats[l], tr_y, te_feats[l], te_y, num_classes=5)
        for l in range(nlayer + 1)
    ]

    # 3) Zero-retraining early-exit / deep-layer drop curve (stop at layer k, apply trained decoder)
    early_exit_acc = []
    for k in range(nlayer + 1):
        _, acc_k = eval_ring(model, test_loader, device, stop_layer=k)
        early_exit_acc.append(acc_k)

    # 4) Per-layer gradient norm on one mini-batch
    model.train()
    batch = next(iter(train_loader))
    model.zero_grad()
    logits, _ = model(
        batch["x"].to(device),
        batch["edge_index"].to(device),
        track_energy=False,
        batch=batch["batch"].to(device),
    )
    loss = F.cross_entropy(logits[batch["target_idx"].to(device)], batch["y"].to(device))
    loss.backward()
    grad_norms = []
    for block in model.blocks:
        sq = sum(p.grad.detach().pow(2).sum().item() for p in block.parameters() if p.grad is not None)
        grad_norms.append(math.sqrt(sq))
    model.zero_grad()

    return {
        "update_ratio": update_ratio.tolist(),
        "rms_norm": rms_norm.tolist(),
        "laplacian_energy": lap_energy.tolist(),
        "linear_probe_acc": probe_acc,
        "early_exit_acc": early_exit_acc,
        "grad_norms": grad_norms,
    }


def run_depth_diagnostics(
    device: torch.device,
    radius: int = 12,
    nlayer: int = 20,
    noise_std: float = 0.2,
    epochs: int = 120,
    nhead: int = 4,
    batch_size: int = 128,
    train_size: int = 600,
    val_size: int = 200,
    test_size: int = 200,
    out_dir: Path = Path("deep_verify_results"),
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"D{radius}_L{nlayer}_s{str(noise_std).replace('.', '')}"
    save_path = out_dir / f"suite2_depth_diagnostics_{tag}.json"
    print(f"\n=== Suite 2: Deep-Layer Activity & Curse-of-Depth Diagnostics (D={radius}, L={nlayer}, sigma={noise_std}) ===")
    diagnostics = {}
    if save_path.exists():
        try:
            diagnostics = json.loads(save_path.read_text(encoding="utf-8"))
        except Exception:
            diagnostics = {}

    for mode in MODES:
        if mode in diagnostics:
            diag = diagnostics[mode]
            print(
                f"[Skip/Resume] {mode:8s} | Full Test Acc={diag['test_acc']*100:.1f}% | "
                f"Probe@L/2={diag['linear_probe_acc'][nlayer//2]*100:.1f}% -> Probe@L={diag['linear_probe_acc'][-1]*100:.1f}%"
            )
            continue
        lr = 3e-4 if mode != "pre" else 1e-3
        res = train_ring_model(
            mode=mode,
            radius=radius,
            nlayer=nlayer,
            noise_std=noise_std,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            nhead=nhead,
            seed=0,
            device=device,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            return_model=True,
        )
        tr_loader, _, te_loader = res["loaders"]
        diag = diagnose_ring_model(res["model"], tr_loader, te_loader, radius=radius, device=device)
        diag["test_acc"] = res["test_acc"]
        diagnostics[mode] = diag
        save_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
        print(
            f"{mode:8s} | Full Test Acc={res['test_acc']*100:.1f}% | "
            f"Probe@L/2={diag['linear_probe_acc'][nlayer//2]*100:.1f}% -> Probe@L={diag['linear_probe_acc'][-1]*100:.1f}% | "
            f"Last-layer update ratio={diag['update_ratio'][-1]:.3f}"
        )

    (out_dir / "suite2_depth_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    plot_depth_diagnostics(diagnostics, radius=radius, nlayer=nlayer, out_path=out_dir / f"fig2_depth_diagnostics_{tag}.png")
    plot_depth_diagnostics(diagnostics, radius=radius, nlayer=nlayer, out_path=out_dir / "fig2_depth_diagnostics.png")
    return diagnostics


def plot_depth_diagnostics(diagnostics: Dict, radius: int, nlayer: int, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    layers_0 = list(range(nlayer + 1))
    layers_1 = list(range(1, nlayer + 1))

    # Panel A: Layerwise Linear Probe Accuracy (proves information arrives at l >= D)
    ax = axes[0, 0]
    for mode in MODES:
        ax.plot(layers_0, [v * 100 for v in diagnostics[mode]["linear_probe_acc"]], label=MODE_LABELS[mode], color=MODE_COLORS[mode], lw=2.2)
    ax.axvline(radius, color="black", linestyle=":", lw=1.5, label=f"Min hops $D={radius}$")
    ax.axhline(20.0, color="gray", linestyle="--", alpha=0.6)
    ax.set(title="A. Layerwise Linear Probe Accuracy", xlabel="Layer $\\ell$", ylabel="Test Probe Acc (%)")
    ax.set_ylim(10, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: Relative Layer Update Ratio (Curse-of-Depth test)
    ax = axes[0, 1]
    for mode in MODES:
        ax.plot(layers_1, diagnostics[mode]["update_ratio"], label=MODE_LABELS[mode], color=MODE_COLORS[mode], lw=2.2)
    ax.set(title="B. Relative Layer Update $\\|X^\\ell - X^{\\ell-1}\\|_F / \\|X^{\\ell-1}\\|_F$", xlabel="Layer $\\ell$", ylabel="Relative Update Ratio")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Representation RMS Norm (Pre-LN norm explosion vs Post-LN boundedness)
    ax = axes[1, 0]
    for mode in MODES:
        ax.plot(layers_0, diagnostics[mode]["rms_norm"], label=MODE_LABELS[mode], color=MODE_COLORS[mode], lw=2.2)
    ax.set(title="C. Layerwise Representation RMS Norm", xlabel="Layer $\\ell$", ylabel="RMS Norm")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Layerwise Laplacian Energy (Post-Training)
    ax = axes[1, 1]
    for mode in MODES:
        vals = [max(v, 1e-12) for v in diagnostics[mode]["laplacian_energy"]]
        ax.plot(layers_0, vals, label=MODE_LABELS[mode], color=MODE_COLORS[mode], lw=2.2)
    ax.set(title="D. Trained Layerwise Laplacian Energy", xlabel="Layer $\\ell$", ylabel="Laplacian Energy")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Suite 3: Real-Graph Sparse-Label Distant-Node Depth Scaling (Cora/Citeseer)
# ---------------------------------------------------------------------------

def _shortest_path_to_train(edge_index: torch.Tensor, num_nodes: int, train_mask: torch.Tensor) -> np.ndarray:
    adj_list = [[] for _ in range(num_nodes)]
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    for u, v in zip(src, dst):
        if u != v:
            adj_list[u].append(v)
            adj_list[v].append(u)
    dist = np.full(num_nodes, -1, dtype=np.int64)
    q = collections.deque()
    for node in torch.where(train_mask)[0].tolist():
        dist[node] = 0
        q.append(node)
    while q:
        u = q.popleft()
        for v in adj_list[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def run_sparse_citation_benchmark(
    device: torch.device,
    datasets: Sequence[str] = ("cora", "citeseer"),
    depths: Sequence[int] = (2, 4, 8, 16, 32, 64),
    k_per_class: int = 2,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 400,
    out_dir: Path = Path("deep_verify_results"),
) -> List[Dict]:
    """Evaluate deep GNNs specifically on distant test nodes (d >= 4 hops from train labels)."""
    from data import load_data

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Suite 3: Real-Graph Sparse-Label Distant-Node Benchmark ({k_per_class} labels/class) ===")
    rows: List[Dict] = []

    for ds_name in datasets:
        base_data = load_data(ds_name, cuda=(device.type == "cuda"), split="legacy", seed=0)
        nclass = int(base_data.y.max().item()) + 1
        num_nodes = base_data.num_nodes
        edges_cpu = base_data.adj.coalesce().indices().cpu()

        for depth in depths:
            for mode in MODES:
                overall_list, near_list, far_list, drop_list = [], [], [], []
                for seed in seeds:
                    set_seed(seed)
                    # Build sparse k-per-class training split
                    train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
                    val_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
                    y_cpu = base_data.y.cpu()
                    rng = np.random.RandomState(1000 + seed)
                    for c in range(nclass):
                        idx = np.where(y_cpu.numpy() == c)[0]
                        rng.shuffle(idx)
                        train_mask[idx[:k_per_class]] = True
                    remaining = np.where(~train_mask.cpu().numpy())[0]
                    rng.shuffle(remaining)
                    val_mask[remaining[:500]] = True
                    test_mask = ~(train_mask | val_mask)

                    dists = _shortest_path_to_train(edges_cpu, num_nodes, train_mask.cpu())
                    test_np = test_mask.cpu().numpy()
                    near_mask = torch.from_numpy(test_np & (dists >= 1) & (dists <= 2)).to(device)
                    far_mask = torch.from_numpy(test_np & (dists >= 4)).to(device)

                    model = build_san(
                        nfeat=base_data.num_features,
                        nhid=32,
                        nclass=nclass,
                        nlayer=depth,
                        nhead=1,
                        mode=mode,
                        dropout=0.5,
                        device=device,
                    )
                    lr = 1e-3 if mode == "pre" else 5e-4
                    warmup = 40 if mode != "pre" else 10
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
                    scheduler = _make_scheduler(optimizer, lr, epochs, warmup)

                    best_val_acc = -1.0
                    best_state = None
                    for ep in range(1, epochs + 1):
                        model.train()
                        optimizer.zero_grad()
                        out, _ = model(base_data.x, base_data.adj, track_energy=False)
                        loss = F.cross_entropy(out[train_mask], base_data.y[train_mask])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()

                        if ep % 5 == 0 or ep == epochs:
                            model.eval()
                            with torch.no_grad():
                                val_out, _ = model(base_data.x, base_data.adj, track_energy=False)
                                val_acc = (val_out[val_mask].argmax(dim=-1) == base_data.y[val_mask]).float().mean().item()
                            if val_acc > best_val_acc:
                                best_val_acc = val_acc
                                best_state = copy.deepcopy(model.state_dict())

                    model.load_state_dict(best_state)
                    model.eval()
                    with torch.no_grad():
                        out, _ = model(base_data.x, base_data.adj, track_energy=False)
                        preds = out.argmax(dim=-1)
                        overall_acc = (preds[test_mask] == base_data.y[test_mask]).float().mean().item()
                        near_acc = (preds[near_mask] == base_data.y[near_mask]).float().mean().item() if near_mask.any() else float("nan")
                        far_acc = (preds[far_mask] == base_data.y[far_mask]).float().mean().item() if far_mask.any() else float("nan")

                        # Skip-top-half deep layer drop ablation
                        half_out, _ = model(base_data.x, base_data.adj, track_energy=False, stop_layer=depth // 2)
                        half_acc = (half_out[test_mask].argmax(dim=-1) == base_data.y[test_mask]).float().mean().item()
                        drop_acc = overall_acc - half_acc

                    overall_list.append(overall_acc)
                    near_list.append(near_acc)
                    far_list.append(far_acc)
                    drop_list.append(drop_acc)
                    rows.append({
                        "dataset": ds_name,
                        "depth": depth,
                        "mode": mode,
                        "seed": seed,
                        "overall_acc": round(overall_acc, 4),
                        "near_acc_d12": round(near_acc, 4),
                        "far_acc_d4p": round(far_acc, 4),
                        "skip_top_half_drop": round(drop_acc, 4),
                        "num_far_nodes": int(far_mask.sum().item()),
                    })

                print(
                    f"{ds_name:8s} L={depth:2d} | {mode:8s} | "
                    f"All={np.mean(overall_list)*100:.1f}% | "
                    f"Near(d<=2)={np.nanmean(near_list)*100:.1f}% | "
                    f"Far(d>=4)={np.nanmean(far_list)*100:.1f}% | "
                    f"DropTopHalf={np.mean(drop_list)*100:+.1f}%"
                )

    (out_dir / "suite3_sparse_citation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_sparse_citation(rows, out_dir / "fig3_sparse_distant_nodes.png")
    return rows


def plot_sparse_citation(rows: List[Dict], out_path: Path) -> None:
    datasets = sorted({r["dataset"] for r in rows})
    depths = sorted({r["depth"] for r in rows})
    fig, axes = plt.subplots(2, len(datasets), figsize=(5.5 * len(datasets), 7.4), squeeze=False)
    for col, ds in enumerate(datasets):
        for row_idx, (metric, title) in enumerate([
            ("far_acc_d4p", f"{ds.upper()}: Far Test Nodes (d ≥ 4 hops from train)"),
            ("overall_acc", f"{ds.upper()}: Overall Test Accuracy (2 labels/class)"),
        ]):
            ax = axes[row_idx, col]
            for mode in MODES:
                means, stds = [], []
                for L in depths:
                    vals = [r[metric] * 100.0 for r in rows if r["dataset"] == ds and r["depth"] == L and r["mode"] == mode]
                    means.append(np.nanmean(vals))
                    stds.append(np.nanstd(vals))
                ax.errorbar(
                    depths,
                    means,
                    yerr=stds,
                    marker="o",
                    lw=2.2,
                    capsize=4,
                    label=MODE_LABELS[mode],
                    color=MODE_COLORS[mode],
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks(depths)
            ax.set_xticklabels([str(d) for d in depths])
            ax.set(title=title, xlabel="Network Depth $L$", ylabel="Accuracy (%)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Verify deep-layer usefulness of Nonlocal SAN")
    parser.add_argument("--suite", choices=("unit", "pilot", "full", "diag", "citation", "all"), default="unit")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="deep_verify_results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--nhead", type=int, default=4)
    args = parser.parse_args()

    device = get_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device: {device}")

    if args.suite in ("unit", "all"):
        run_unit_tests(device, epochs=50, nhead=args.nhead)
    if args.suite == "pilot":
        run_ring_benchmark(
            device,
            configs=[(16, 24), (32, 40)],
            noise_stds=[0.0, 0.2, 0.5],
            lrs=[1e-3, 3e-4, 1e-4],
            seeds=[0],
            epochs=args.epochs,
            nhead=args.nhead,
            out_dir=out_dir,
        )
    if args.suite in ("full", "all"):
        run_ring_benchmark(
            device,
            configs=[(8, 16), (16, 24), (24, 32), (32, 40)],
            noise_stds=[0.0, 0.2],
            lrs=[1e-3, 3e-4, 1e-4],
            seeds=[0, 1, 2],
            epochs=args.epochs,
            nhead=args.nhead,
            out_dir=out_dir,
        )
    if args.suite in ("diag", "all"):
        run_depth_diagnostics(device, radius=16, nlayer=24, noise_std=0.2, epochs=args.epochs, nhead=args.nhead, out_dir=out_dir)
    if args.suite in ("citation", "all"):
        run_sparse_citation_benchmark(device, out_dir=out_dir)


if __name__ == "__main__":
    main()
