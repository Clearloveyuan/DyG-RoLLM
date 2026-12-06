"""DyG-RoLLM model."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import DynamicGraphEncoder
from .prototypes import RolePrototypes


@dataclass
class SnapshotOutput:
    state: torch.Tensor
    z_role: torch.Tensor
    z_comm: torch.Tensor
    logits: torch.Tensor
    assign: torch.Tensor
    pi: torch.Tensor


class ClusteringHead(nn.Module):
    """Soft assignment C^t = softmax(sim(z^comm, mu^t) / tau_c) with learnable centroids (Eq. 5)."""

    def __init__(self, num_snapshots: int, num_clusters: int, dim: int, tau: float):
        super().__init__()
        self.centroids = nn.Parameter(F.normalize(torch.randn(num_snapshots, num_clusters, dim), dim=-1))
        self.tau = tau

    def forward(self, t: int, z: torch.Tensor) -> torch.Tensor:
        mu = F.normalize(self.centroids[t], dim=-1)
        return F.normalize(z, dim=-1) @ mu.t() / self.tau


class DyGRoLLM(nn.Module):
    def __init__(self, in_dim: int, num_snapshots: int, num_clusters: int, model_cfg):
        super().__init__()
        self.encoder = DynamicGraphEncoder(in_dim, model_cfg)
        self.cluster_head = ClusteringHead(num_snapshots, num_clusters, model_cfg.comm_dim, model_cfg.tau_c)
        self.prototypes = RolePrototypes(model_cfg.role_dim, tau=model_cfg.tau_r,
                                         noise=model_cfg.prototype_noise, prior_mode=model_cfg.prior_mode)
        self.num_clusters = num_clusters

    def forward_snapshot(self, t: int, x: torch.Tensor, edge_index: torch.Tensor,
                         active: torch.Tensor, state: torch.Tensor) -> SnapshotOutput:
        state, z_role, z_comm = self.encoder(x, edge_index, active, state)
        logits = self.cluster_head(t, z_comm)
        return SnapshotOutput(state, z_role, z_comm, logits, torch.softmax(logits, -1),
                              self.prototypes.assign(z_role))

    @torch.no_grad()
    def set_centroids(self, t: int, centroids: torch.Tensor) -> None:
        self.cluster_head.centroids[t].copy_(F.normalize(centroids, dim=-1))
