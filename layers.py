import torch
import torch.nn as nn 
import numpy as np 

class GraphConv(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConv, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(1, out_features))
        else:
            self.register_parameter("bias", None)

        self.in_features = in_features
        self.out_features = out_features
        self.reset_parameters()
        
    def reset_parameters(self):
        stdv = 1. / np.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
            
    def forward(self, input, adj):
        h = torch.mm(input, self.weight)
        output = torch.spmm(adj, h)
        if self.bias is not None:
            return output + self.bias
        return output

    def __repr__(self):
        return self.__class__.__name__ + "({}->{})".format(
                    self.in_features, self.out_features)

class GraphAttConv(nn.Module):
    def __init__(self, in_features, out_features, heads, dropout):
        super(GraphAttConv, self).__init__()
        assert out_features % heads == 0
        out_perhead = out_features // heads

        self.graph_atts = nn.ModuleList([GraphAttConvOneHead(
               in_features, out_perhead, dropout=dropout) for _ in range(heads)])

        self.in_features = in_features
        self.out_perhead = out_perhead
        self.heads = heads

    def reset_parameters(self):
        for layer in self.graph_atts:
            layer.reset_parameters()

    def forward(self, input, adj):
        output = torch.cat([att(input, adj) for att in self.graph_atts], dim=1)
        # notice that original GAT use elu as activation func. 
        return output

    def __repr__(self):
        return self.__class__.__name__ + "({}->[{}x{}])".format(
                    self.in_features, self.heads, self.out_perhead)
   
class GraphAttConvOneHead(nn.Module):
    """
    Sparse version GAT layer, single head
    """

    def __init__(self, in_features, out_features, dropout=0.6, alpha=0.2):
        super(GraphAttConvOneHead, self).__init__()
        self.weight = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        self.a = nn.Parameter(torch.zeros(size=(1, 2*out_features)))

        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight.data, gain=nn.init.calculate_gain('relu'))  # look at here
        nn.init.xavier_normal_(self.a.data, gain=nn.init.calculate_gain('relu'))
    def forward(self, input, adj):
        edge = adj.coalesce().indices()
        h = torch.mm(input, self.weight)
        # Self-attention on the nodes - Shared attention mechanism
        edge_h = torch.cat((h[edge[0, :], :], h[edge[1, :], :]), dim=1).t() # edge_h: 2*D x E
        # do softmax for each row, this need index of each row, and for each row do softmax over it
        alpha = self.leakyrelu(self.a.mm(edge_h).squeeze(0)) # E
        n = len(input)
        alpha = softmax(alpha, edge[0], n)
        messages = self.dropout(alpha).unsqueeze(1) * h[edge[1]]
        return torch.zeros_like(h).index_add(0, edge[0], messages)

def LaplacianEnergy(x, adj, degree=None):
    """Equation (6) when degree contains the vertex measure."""
    squared = (torch.sparse.mm(adj, x) - x).square().sum(dim=1)
    if degree is not None:
        squared = squared * degree
    return squared.mean()


def softmax(src, index, num_nodes):
    maxima = src.new_full((num_nodes,), -torch.inf)
    maxima.scatter_reduce_(0, index, src.detach(), reduce="amax")
    weights = (src - maxima[index]).exp()
    totals = src.new_zeros(num_nodes).scatter_add_(0, index, weights)
    return weights / totals[index]


class SparseSelfAttention(nn.Module):
    """Neighborhood dot-product attention with optional Equation (19) scaling."""

    def __init__(self, width, heads, nonlocal_mp=False):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError("Hidden width must be divisible by the number of heads")
        self.heads = heads
        self.head_width = width // heads
        self.nonlocal_mp = nonlocal_mp
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, x, edges, batch=None):
        n, width = x.shape
        h = self.heads
        d_h = self.head_width
        row, col = edges

        query = self.query(x).view(n, h, d_h)
        key = self.key(x).view(n, h, d_h)

        # Vectorized multi-head sparse dot-product attention (exact match to per-head loop)
        logits = (query[row] * key[col]).sum(dim=-1) * (d_h ** -0.5)  # [E, H]
        row_exp = row.unsqueeze(1).expand(-1, h)
        maxima = logits.new_full((n, h), -torch.inf)
        maxima.scatter_reduce_(0, row_exp, logits.detach(), reduce="amax")
        weights = (logits - maxima[row]).exp()
        totals = logits.new_zeros((n, h)).scatter_add_(0, row_exp, weights)
        weights = weights / totals[row]  # [E, H]

        # Per-head neighborhood aggregation: [n, H, width]
        messages_on_edges = weights.unsqueeze(2) * x[col].unsqueeze(1)
        aggregated = x.new_zeros((n, h, width)).index_add(0, row, messages_on_edges)

        # Per-head linear value projection: [n, H, d_h]
        value_weight = self.value.weight.view(h, d_h, width)
        message = torch.einsum("nhw,hdw->nhd", aggregated, value_weight)

        if self.nonlocal_mp:
            diff_sq = (aggregated - x.unsqueeze(1)).square().sum(dim=2)  # [n, H]
            if batch is None:
                scale = diff_sq.mean(dim=0).view(1, h, 1)
            else:
                num_graphs = int(batch.max().item()) + 1
                b_exp = batch.unsqueeze(1).expand(-1, h)
                graph_sum = diff_sq.new_zeros((num_graphs, h)).scatter_add_(0, b_exp, diff_sq)
                ones = diff_sq.new_ones((n, 1))
                graph_cnt = diff_sq.new_zeros((num_graphs, 1)).scatter_add_(0, batch.unsqueeze(1), ones)
                scale = (graph_sum / graph_cnt.clamp_min(1.0))[batch].unsqueeze(2)  # [n, H, 1]
            message = message * scale

        return self.output(message.reshape(n, width))
