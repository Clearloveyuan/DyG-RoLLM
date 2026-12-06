"""Graph attention layer in plain PyTorch (no PyG dependency)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def edge_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Softmax of edge scores (E, H) over the incoming edges of every destination node (Eq. 2)."""
    h = scores.size(1)
    idx = index.unsqueeze(1).expand(-1, h)
    smax = torch.full((num_nodes, h), float("-inf"), device=scores.device, dtype=scores.dtype)
    smax = smax.scatter_reduce(0, idx, scores, reduce="amax", include_self=True)
    ex = torch.exp(scores - smax.gather(0, idx))
    denom = torch.zeros((num_nodes, h), device=scores.device, dtype=scores.dtype).index_add_(0, index, ex)
    return ex / (denom.gather(0, idx) + 1e-16)


def _gather_aggregate(h: torch.Tensor, alpha: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
                      n: int, max_elems: int = 2 ** 27) -> torch.Tensor:
    """out[i, k] = sum over edges (j -> i) of alpha[e, k] * h[j, k]   (h: (N, H, d), alpha: (E, H))."""
    heads, d = h.size(1), h.size(2)
    out = torch.zeros((n, heads, d), device=h.device, dtype=h.dtype)
    step = max(1, max_elems // (heads * d))
    for s in range(0, src.numel(), step):
        e = slice(s, s + step)
        out.index_add_(0, dst[e], alpha[e].unsqueeze(-1) * h[src[e]])
    return out


class GATConv(nn.Module):
    """h_i = sum_{j in N_i ∪ {i}} alpha_ij W h_j, heads concatenated."""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 8, attn_dropout: float = 0.1,
                 negative_slope: float = 0.2):
        super().__init__()
        assert out_dim % heads == 0
        self.heads, self.head_dim = heads, out_dim // heads
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        h = self.lin(x).view(n, self.heads, self.head_dim)
        a_src = (h * self.att_src).sum(-1)
        a_dst = (h * self.att_dst).sum(-1)
        e = F.leaky_relu(a_src[src] + a_dst[dst], self.negative_slope)
        alpha = self.attn_dropout(edge_softmax(e, dst, n))
        index = edge_index.flip(0)
        if torch.are_deterministic_algorithms_enabled():
            return _gather_aggregate(h, alpha, src, dst, n).reshape(n, -1) + self.bias
        out = torch.stack([
            torch.sparse.mm(torch.sparse_coo_tensor(index, alpha[:, k].contiguous(), (n, n), is_coalesced=True,
                                                    check_invariants=False), h[:, k])
            for k in range(self.heads)], dim=1)
        return out.reshape(n, -1) + self.bias
