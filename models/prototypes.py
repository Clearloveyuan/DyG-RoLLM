"""Interpretable node-role prototypes (paper Sec. 4.2)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ROLE_NAMES = ["Leader", "Contributor", "Wanderer", "Connector", "Newcomer"]
ROLE_FEATURE_NAMES = ["degree", "betweenness", "closeness", "clustering", "intra_density",
                      "volatility", "stability", "recency"]

PRIOR_PAPER = [
    [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
]
PRIOR_GRADED = [
    [0.95, 0.25, 0.95, 0.40, 0.90, 0.05, 0.95, 0.0],
    [0.55, 0.20, 0.50, 0.60, 0.90, 0.10, 0.90, 0.0],
    [0.15, 0.45, 0.15, 0.10, 0.45, 0.60, 0.40, 0.0],
    [0.70, 0.80, 0.60, 0.10, 0.35, 0.20, 0.75, 0.0],
    [0.20, 0.30, 0.20, 0.20, 0.60, 0.90, 0.10, 1.0],
]


def prior_matrix(mode: str) -> torch.Tensor:
    return torch.tensor(PRIOR_GRADED if mode == "graded" else PRIOR_PAPER, dtype=torch.float32)


class RolePrototypes(nn.Module):
    """p_i = MLP_theta1(f_prior_i) + eps_i  (Eq. 9), and the soft role assignment pi (Eq. 10)."""

    def __init__(self, role_dim: int, num_features: int = 8, num_roles: int = 5,
                 tau: float = 0.5, noise: float = 0.01, prior_mode: str = "paper"):
        super().__init__()
        prior = prior_matrix(prior_mode)
        assert prior.shape == (num_roles, num_features)
        self.register_buffer("prior", prior)
        self.register_buffer("eps", torch.randn(num_roles, role_dim) * noise)
        self.mlp = nn.Sequential(
            nn.Linear(num_features, 128), nn.GELU(), nn.Linear(128, role_dim))
        self.tau = tau

    def prototypes(self) -> torch.Tensor:
        return self.mlp(self.prior) + self.eps

    def assign(self, z_role: torch.Tensor) -> torch.Tensor:
        p = F.normalize(self.prototypes(), dim=-1)
        z = F.normalize(z_role, dim=-1)
        return torch.softmax(z @ p.t() / self.tau, dim=-1)

    @torch.no_grad()
    def prior_assignment(self, role_feats: torch.Tensor, tau: float) -> torch.Tensor:
        """pi_prior_i = softmax_k(-||f_i - f_prior_k||^2 / tau)."""
        d = torch.cdist(role_feats, self.prior).pow(2)
        return torch.softmax(-d / tau, dim=-1)
