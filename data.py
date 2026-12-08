from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.datasets import Coauthor, Planetoid
from torch_geometric.transforms import LargestConnectedComponents

DATA_ROOT = Path(__file__).resolve().parent / "data"
DATASETS = ("cora", "citeseer", "pubmed", "cs", "physics")


def load_data(data_name="cora", cuda=False, *, split="legacy", seed=0):
    name = data_name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {data_name}")
    dataset = Coauthor if name in {"cs", "physics"} else Planetoid
    data = dataset(str(DATA_ROOT / name), name)[0]
    if split == "legacy" and dataset is Planetoid:
        data = LargestConnectedComponents()(data)
        data.test_mask = ~(data.train_mask | data.val_mask)
    else:
        order = torch.randperm(data.num_nodes, generator=torch.Generator().manual_seed(seed))
        train_end = 3 * data.num_nodes // 5
        val_end = 4 * data.num_nodes // 5
        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask = torch.zeros_like(data.train_mask)
        data.train_mask[order[:train_end]] = True
        data.val_mask[order[train_end:val_end]] = True
        data.test_mask = ~(data.train_mask | data.val_mask)

    n = data.num_nodes
    edges = data.edge_index.numpy()
    adj = sp.csr_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n, n))
    adj = adj.maximum(adj.T).maximum(sp.eye(n, format="csr"))
    adj.data.fill(1)
    data.degree = torch.from_numpy(np.asarray(adj.sum(axis=1)).ravel()).float()
    data.adj = to_torch_sparse(normalize_adj_row(adj))
    return data.cuda() if cuda else data


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    # add self-loop and normalization also affects performance a lot 
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def normalize_adj_row(adj):
    """Row-normalize sparse matrix"""
    rowsum = np.array(adj.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(adj)
    return mx 

def to_torch_sparse(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()

def row_l1_normalize(X):
    norm = 1e-6 + X.sum(dim=1, keepdim=True)
    return X/norm

