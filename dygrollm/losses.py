"""Training objectives (paper Sec. 4)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

EPS = 1e-12


def _degree(und_edges: torch.Tensor, n: int, dtype) -> torch.Tensor:
    return torch.zeros(n, device=und_edges.device, dtype=dtype).index_add_(
        0, und_edges.reshape(-1), torch.ones(und_edges.numel(), device=und_edges.device, dtype=dtype))


def modularity(x: torch.Tensor, und_edges: torch.Tensor) -> torch.Tensor:
    """Q(X) = Tr(X^T B X) / (2m) through the linear-time decomposition of Eq.(6)."""
    m = und_edges.size(0)
    if m == 0:
        return x.sum() * 0
    deg = _degree(und_edges, x.size(0), x.dtype)
    intra = (x[und_edges[:, 0]] * x[und_edges[:, 1]]).sum()
    null = (deg.unsqueeze(1) * x).sum(0).pow(2).sum() / (2 * m)
    return (2 * intra - null) / (2 * m)


def embedding_modularity(z: torch.Tensor, und_edges: torch.Tensor) -> torch.Tensor:
    """Eq.(6) on the cluster subspace."""
    return modularity(F.normalize(z, dim=-1), und_edges)


def temporal_smoothing_loss(c_t: torch.Tensor, c_prev: torch.Tensor, persistent: torch.Tensor,
                            delta: torch.Tensor, alpha: float) -> torch.Tensor:
    """Eq.(7)."""
    if persistent.sum() == 0:
        return c_t.sum() * 0
    diff = (c_t[persistent] - c_prev[persistent]).pow(2).sum(-1)
    return (diff * torch.exp(-alpha * delta[persistent])).mean()


def prototype_loss(pi: torch.Tensor, active: torch.Tensor, lambda2: float) -> torch.Tensor:
    """Eq.(11)."""
    pa = pi[active]
    attract = -torch.log(pa.max(dim=-1).values + EPS).mean()
    usage = pa.mean(0)
    neg_entropy = (usage * torch.log(usage + EPS)).sum()
    return attract + lambda2 * neg_entropy


def role_grounding_loss(pi: torch.Tensor, pi_prior: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """KL(pi_prior || pi)."""
    return F.kl_div(torch.log(pi[active] + EPS), pi_prior[active], reduction="batchmean")


def role_temporal_loss(pi_t: torch.Tensor, pi_prev: torch.Tensor, persistent: torch.Tensor,
                       delta: torch.Tensor, alpha: float) -> torch.Tensor:
    """Role analogue of Eq.(7)."""
    if persistent.sum() == 0:
        return pi_t.sum() * 0
    diff = (pi_t[persistent] - pi_prev[persistent]).abs().sum(-1)
    return (diff * torch.exp(-alpha * delta[persistent])).mean()


def consistency_loss(c: torch.Tensor, q_idx: torch.Tensor, q: torch.Tensor,
                     tau_conf: float) -> Optional[torch.Tensor]:
    """Eq.(16)."""
    if q_idx.numel() == 0:
        return None
    conf = q.max(dim=-1).values > tau_conf
    if conf.sum() == 0:
        return None
    return -(q[conf] * torch.log(c[q_idx[conf]] + EPS)).sum(-1).mean()


def agreement(c: torch.Tensor, q_idx: torch.Tensor, q: torch.Tensor, n_active: int) -> float:
    """A^t of Eq.(15)."""
    if q_idx.numel() == 0 or n_active <= 0:
        return 1.0
    disagree = (c[q_idx].argmax(-1) != q.argmax(-1)).sum().item()
    return 1.0 - disagree / float(n_active)
