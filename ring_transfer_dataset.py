"""RingTransfer and SymmetricRingTransfer long-range datasets.

1. RingTransferDataset: standard single-ring long-range transfer task (N = 2D).
2. SymmetricRingTransferDataset (Leakage-Proof for Global-Scalar GNNs!):
   Places C disjoint identical rings of radius D inside each sample graph and
   assigns a random permutation of ALL C classes {0, ..., C-1} to the C source
   nodes (one per ring). Only Ring 0's antipodal node (distance D from source 0)
   carries `is_target = 1`, and its supervision label is the class placed on
   Ring 0. Because every graph contains the EXACT same multiset of all C class
   labels at isomorphic source positions, ANY permutation-invariant global graph
   scalar (including Nonlocal SAN's Eq. (19) energy scalar s_h^l) is
   mathematically invariant to the target label for every layer l < D!
   Thus beating 1/C accuracy is provably impossible without genuine D-hop
   message passing through deep layers.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset


def build_ring_edges(num_nodes: int, add_self_loops: bool = True) -> torch.Tensor:
    """Return [2, E] edge_index for undirected ring C_N (with optional self-loops)."""
    idx = torch.arange(num_nodes, dtype=torch.long)
    fwd = torch.stack([idx, (idx + 1) % num_nodes], dim=0)
    bwd = torch.stack([idx, (idx - 1) % num_nodes], dim=0)
    if add_self_loops:
        loops = torch.stack([idx, idx], dim=0)
        return torch.cat([fwd, bwd, loops], dim=1)
    return torch.cat([fwd, bwd], dim=1)


def build_multi_ring_edges(radius: int, num_rings: int, add_self_loops: bool = True) -> torch.Tensor:
    """Return [2, E] edge_index for `num_rings` disjoint identical rings of radius D."""
    ring_n = 2 * radius
    single = build_ring_edges(ring_n, add_self_loops=add_self_loops)
    offsets = torch.arange(num_rings, dtype=torch.long) * ring_n
    return (single.unsqueeze(0) + offsets.view(num_rings, 1, 1)).permute(1, 0, 2).reshape(2, -1)


def build_multi_ring_sparse_adj(radius: int, num_rings: int = 1) -> torch.Tensor:
    """Row-normalized sparse adjacency matrix with self-loops (matching data.py)."""
    num_nodes = num_rings * 2 * radius
    edges = build_multi_ring_edges(radius, num_rings, add_self_loops=True)
    deg = torch.bincount(edges[0], minlength=num_nodes).float()
    vals = 1.0 / deg[edges[0]]
    return torch.sparse_coo_tensor(edges, vals, (num_nodes, num_nodes)).coalesce()


def build_ring_sparse_adj(num_nodes: int) -> torch.Tensor:
    """Row-normalized sparse adjacency matrix for a single ring."""
    return build_multi_ring_sparse_adj(radius=num_nodes // 2, num_rings=1)


class RingTransferDataset(Dataset):
    """Standard single-ring RingTransfer dataset (N = 2D)."""

    def __init__(
        self,
        radius: int,
        num_samples: int,
        num_classes: int = 5,
        noise_std: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        if radius < 1:
            raise ValueError("radius D must be >= 1")
        self.radius = radius
        self.num_rings = 1
        self.num_nodes = 2 * radius
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.noise_std = float(noise_std)
        self.num_features = num_classes + 2

        gen = torch.Generator().manual_seed(seed)
        sources = torch.randint(0, self.num_nodes, (num_samples,), generator=gen)
        targets = (sources + radius) % self.num_nodes
        labels = torch.randint(0, num_classes, (num_samples,), generator=gen)

        if self.noise_std > 0.0:
            x = torch.randn(num_samples, self.num_nodes, self.num_features, generator=gen) * self.noise_std
        else:
            x = torch.zeros(num_samples, self.num_nodes, self.num_features)

        x[:, :, num_classes:] = 0.0
        sample_idx = torch.arange(num_samples)
        x[sample_idx, sources, :num_classes] = 0.0
        x[sample_idx, sources, labels] = 1.0
        x[sample_idx, sources, num_classes] = 1.0
        x[sample_idx, targets, num_classes + 1] = 1.0

        self.x = x
        self.targets = targets
        self.labels = labels
        self.base_edges = build_ring_edges(self.num_nodes, add_self_loops=True)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        return self.x[idx], self.targets[idx], self.labels[idx]


class SymmetricRingTransferDataset(Dataset):
    """Fully S_C-symmetric C-ring RingTransfer (ZERO global-scalar leakage at ALL layers!).

    Each graph contains C disjoint identical rings of length 2D (total N = C * 2D nodes).
    All C classes {0, ..., C-1} appear ONCE per graph (one on each ring's source),
    randomly permuted, AND EVERY ring's antipodal node (distance D from its source)
    carries `is_target = 1` and is supervised to predict its own ring's class.

    Because permuting the C classes is an EXACT automorphism of the entire graph at
    EVERY layer l = 1, 2, ..., L (even after midpoint collisions at l = D/2!), ANY
    graph-level permutation-invariant scalar (including Nonlocal SAN's Eq. (19) energy
    s_h^l) carries STRICTLY ZERO bits about which ring holds which class at EVERY layer!
    The ONLY way to exceed 1/C accuracy is genuine D-hop message passing.
    """

    def __init__(
        self,
        radius: int,
        num_samples: int,
        num_classes: int = 5,
        noise_std: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        if radius < 1:
            raise ValueError("radius D must be >= 1")
        self.radius = radius
        self.num_rings = num_classes
        self.ring_len = 2 * radius
        self.num_nodes = self.num_rings * self.ring_len
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.noise_std = float(noise_std)
        self.num_features = num_classes + 2

        gen = torch.Generator().manual_seed(seed)
        if self.noise_std > 0.0:
            x = torch.randn(num_samples, self.num_nodes, self.num_features, generator=gen) * self.noise_std
        else:
            x = torch.zeros(num_samples, self.num_nodes, self.num_features)
        x[:, :, num_classes:] = 0.0

        targets = torch.empty((num_samples, num_classes), dtype=torch.long)
        labels = torch.empty((num_samples, num_classes), dtype=torch.long)

        for i in range(num_samples):
            perm = torch.randperm(num_classes, generator=gen)
            for r in range(num_classes):
                base = r * self.ring_len
                src_local = int(torch.randint(0, self.ring_len, (1,), generator=gen).item())
                src_node = base + src_local
                tgt_node = base + ((src_local + radius) % self.ring_len)
                cls = int(perm[r].item())
                x[i, src_node, :num_classes] = 0.0
                x[i, src_node, cls] = 1.0
                x[i, src_node, num_classes] = 1.0      # is_source on EVERY ring
                x[i, tgt_node, num_classes + 1] = 1.0  # is_target on EVERY ring
                targets[i, r] = tgt_node
                labels[i, r] = cls

        self.x = x
        self.targets = targets
        self.labels = labels
        self.base_edges = build_multi_ring_edges(radius, num_classes, add_self_loops=True)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        return self.x[idx], self.targets[idx], self.labels[idx]


def make_ring_collate(num_nodes: int, base_edges: torch.Tensor):
    """Fast batch collator supporting both single-target and multi-target graphs."""

    def collate(items):
        xs, targets, labels = zip(*items)
        B = len(xs)
        x = torch.cat(xs, dim=0)  # [B * N, F]
        offsets = torch.arange(B, dtype=torch.long) * num_nodes
        edge_index = (base_edges.unsqueeze(0) + offsets.view(B, 1, 1)).permute(1, 0, 2).reshape(2, -1)
        batch = torch.arange(B, dtype=torch.long).repeat_interleave(num_nodes)
        t_stack = torch.stack(targets, dim=0)
        y_stack = torch.stack(labels, dim=0)
        if t_stack.ndim == 2:
            target_idx = (t_stack + offsets.unsqueeze(1)).reshape(-1)
            y = y_stack.reshape(-1)
        else:
            target_idx = t_stack + offsets
            y = y_stack
        return {
            "x": x,
            "edge_index": edge_index,
            "batch": batch,
            "target_idx": target_idx,
            "y": y,
            "num_graphs": B,
            "num_nodes_per_graph": num_nodes,
        }

    return collate


def build_ring_loaders(
    radius: int,
    noise_std: float = 0.0,
    num_classes: int = 5,
    train_size: int = 2000,
    val_size: int = 500,
    test_size: int = 500,
    batch_size: int = 64,
    data_seed: int = 1234,
    symmetric: bool = True,
):
    """Create shared fixed-seed Train/Val/Test DataLoaders (default: leakage-proof SymmetricRingTransfer)."""
    ds_cls = SymmetricRingTransferDataset if symmetric else RingTransferDataset
    train_ds = ds_cls(radius, train_size, num_classes, noise_std, seed=data_seed)
    val_ds = ds_cls(radius, val_size, num_classes, noise_std, seed=data_seed + 1)
    test_ds = ds_cls(radius, test_size, num_classes, noise_std, seed=data_seed + 2)
    collate_fn = make_ring_collate(train_ds.num_nodes, train_ds.base_edges)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader, train_ds.num_features, num_classes
