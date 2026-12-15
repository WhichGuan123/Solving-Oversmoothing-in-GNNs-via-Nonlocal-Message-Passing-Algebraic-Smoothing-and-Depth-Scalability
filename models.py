import torch
from torch import nn

from layers import GraphAttConv, GraphConv, LaplacianEnergy, SparseSelfAttention

class DeepGCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass,  nlayer=2, **kwargs):
        super(DeepGCN, self).__init__()
        assert nlayer >= 1 
        self.hidden_layers = nn.ModuleList([
            GraphConv(nfeat if i==0 else nhid, nhid) 
            for i in range(nlayer-1)
        ])
        self.out_layer = GraphConv(nfeat if nlayer==1 else nhid , nclass)
        self.relu = nn.ReLU(True)
    def reset_parameters(self):
        for layer in self.hidden_layers:
            layer.reset_parameters()
        self.out_layer.reset_parameters()
    def forward(self, x, adj, degree=None, *, track_energy=True):
        energylist = list()
        for i, layer in enumerate(self.hidden_layers):
            x = layer(x, adj)
            x = self.relu(x)
            if track_energy:
                energylist.append(LaplacianEnergy(x, adj, degree))

        x = self.out_layer(x, adj)
        if track_energy:
            energylist.append(LaplacianEnergy(x, adj, degree))
        return x, torch.stack(energylist) if track_energy else None

class DeepGAT(nn.Module):
    def __init__(self, nfeat, nhid, nclass,  nlayer=2 , nhead=1, **kwargs):
        super(DeepGAT, self).__init__()
        assert nlayer >= 1
        self.hidden_layers = nn.ModuleList([
            GraphAttConv(nfeat if i==0 else nhid, nhid, nhead,dropout= False)
            for i in range(nlayer-1)
        ])
        self.out_layer = GraphAttConv(nfeat if nlayer==1 else nhid, nclass, 1,dropout= False)


        self.relu = nn.ReLU(True)

    def reset_parameters(self):
        for layer in self.hidden_layers:
            layer.reset_parameters()
        self.out_layer.reset_parameters()
    def forward(self, x, adj, degree=None, *, track_energy=True):
        energylist = list()
        for i, layer in enumerate(self.hidden_layers):
            x = layer(x, adj)
            x = self.relu(x)
            if track_energy:
                energylist.append(LaplacianEnergy(x, adj, degree))


        x = self.out_layer(x, adj)
        if track_energy:
            energylist.append(LaplacianEnergy(x, adj, degree))
        return x, torch.stack(energylist) if track_energy else None

class SANBlock(nn.Module):
    def __init__(self, width, heads, mode):
        super().__init__()
        self.pre_norm = mode == "pre"
        self.attention = SparseSelfAttention(width, heads, mode == "nonlocal")
        self.message_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, x, edges, batch=None):
        if self.pre_norm:  # Equation (10)
            x = x + self.attention(self.message_norm(x), edges, batch=batch)
            return x + self.ffn(self.ffn_norm(x))
        # Equations (9) and (19)
        x = self.message_norm(x + self.attention(x, edges, batch=batch))
        return self.ffn_norm(x + self.ffn(x))


class SAN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, nlayer=2, nhead=1, mode="nonlocal", dropout=0.5):
        super().__init__()
        if nlayer < 1 or mode not in {"pre", "post", "nonlocal"}:
            raise ValueError("SAN requires positive depth and mode pre, post or nonlocal")
        self.encoder = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(nfeat, nhid), nn.ReLU(), nn.Linear(nhid, nhid)
        )
        self.blocks = nn.ModuleList(SANBlock(nhid, nhead, mode) for _ in range(nlayer))
        self.decoder = nn.Linear(nhid, nclass)

    def forward(
        self,
        x,
        adj,
        degree=None,
        *,
        track_energy=True,
        batch=None,
        return_hidden=False,
        stop_layer=None,
    ):
        edges = adj.coalesce().indices() if adj.is_sparse else adj
        x = self.encoder(x)
        energies = []
        hiddens = [x] if return_hidden else None
        limit = len(self.blocks) if stop_layer is None else max(0, min(stop_layer, len(self.blocks)))
        for block in self.blocks[:limit]:
            x = block(x, edges, batch=batch)
            if return_hidden:
                hiddens.append(x)
            if track_energy:
                if not adj.is_sparse:
                    raise ValueError("track_energy=True requires a sparse adjacency matrix")
                energies.append(LaplacianEnergy(x, adj, degree))
        logits = self.decoder(x)
        energy_tensor = torch.stack(energies) if (track_energy and energies) else None
        if return_hidden:
            return logits, energy_tensor, hiddens
        return logits, energy_tensor
