"""Clustering-aware dynamic graph encoder (paper Sec. 4.1.1)."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrizations

from .layers import GATConv


class SpatialEncoder(nn.Module):
    """L-layer multi-head GAT (Eq. 1-2) with residual connections and LayerNorm."""

    def __init__(self, in_dim: int, hidden: int, num_layers: int, heads: int,
                 dropout: float, attn_dropout: float):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.convs = nn.ModuleList(GATConv(hidden, hidden, heads, attn_dropout) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.input(x))
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(F.relu(norm(conv(h, edge_index))))
        return h


class OrthogonalDecomposition(nn.Module):
    """z = [W_role s || W_comm s]  with  W_role W_comm^T = 0  (Eq. 4, Proposition 1)."""

    def __init__(self, dim: int, role_dim: int, comm_dim: int):
        super().__init__()
        assert role_dim + comm_dim <= dim
        self.role_dim, self.comm_dim = role_dim, comm_dim
        self.q = parametrizations.orthogonal(nn.Linear(dim, dim, bias=False))

    def weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.q.weight
        return w[: self.role_dim], w[self.role_dim: self.role_dim + self.comm_dim]

    def forward(self, s_role: torch.Tensor, s_comm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_role, w_comm = self.weights()
        return s_role @ w_role.t(), s_comm @ w_comm.t()

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        w_role, w_comm = self.weights()
        return (w_role @ w_comm.t()).abs().max().item()


class DynamicGraphEncoder(nn.Module):
    def __init__(self, in_dim: int, cfg):
        super().__init__()
        self.spatial = SpatialEncoder(in_dim, cfg.hidden_dim, cfg.num_layers, cfg.heads,
                                      cfg.dropout, cfg.attn_dropout)
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.state_norm = nn.LayerNorm(cfg.hidden_dim)
        self.decomp = OrthogonalDecomposition(cfg.hidden_dim, cfg.role_dim, cfg.comm_dim)
        self.hidden_dim = cfg.hidden_dim

    def init_state(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(num_nodes, self.hidden_dim, device=device)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, active: torch.Tensor,
                state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.spatial(x, edge_index)
        idx = active.nonzero(as_tuple=True)[0]
        new_state = state.clone()
        new_state[idx] = self.gru(h[idx], state[idx])
        s = self.state_norm(new_state)
        z_role, z_comm = self.decomp(s, s)
        return new_state, z_role, z_comm
