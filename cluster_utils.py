"""Spherical k-means (GPU) and helpers for choosing the number of clusters."""
from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger("dygrollm")


def _chunked_argmax_sim(x: torch.Tensor, c: torch.Tensor, chunk: int = 262_144):
    best_sim = torch.empty(x.size(0), device=x.device)
    best_idx = torch.empty(x.size(0), dtype=torch.long, device=x.device)
    for s in range(0, x.size(0), chunk):
        sim = x[s: s + chunk] @ c.t()
        best_sim[s: s + chunk], best_idx[s: s + chunk] = sim.max(1)
    return best_sim, best_idx


@torch.no_grad()
def kmeans_pp_init(x: torch.Tensor, k: int, gen: torch.Generator, sample: int = 50_000) -> torch.Tensor:
    if x.size(0) > sample:
        x = x[torch.randperm(x.size(0), generator=gen, device="cpu")[:sample].to(x.device)]
    first = torch.randint(x.size(0), (1,), generator=gen).item()
    cents = [x[first]]
    dist = 1.0 - x @ cents[0]
    for _ in range(1, k):
        prob = dist.clamp(min=0) ** 2
        if prob.sum() <= 0:
            idx = torch.randint(x.size(0), (1,), generator=gen).item()
        else:
            idx = torch.multinomial((prob / prob.sum()).cpu(), 1, generator=gen).item()
        cents.append(x[idx])
        dist = torch.minimum(dist, 1.0 - x @ x[idx])
    return torch.stack(cents)


@torch.no_grad()
def spherical_kmeans(x: torch.Tensor, k: int, iters: int = 30, init: Optional[torch.Tensor] = None,
                     seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    x = F.normalize(x.float(), dim=-1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c = F.normalize(init.float(), dim=-1).clone() if init is not None else kmeans_pp_init(x, k, gen)
    lab = None
    for _ in range(iters):
        sim, new_lab = _chunked_argmax_sim(x, c)
        if lab is not None and (new_lab == lab).float().mean() > 0.9999:
            lab = new_lab
            break
        lab = new_lab
        acc = torch.zeros_like(c).index_add_(0, lab, x)
        counts = torch.bincount(lab, minlength=k)
        empty = (counts == 0).nonzero(as_tuple=True)[0]
        if empty.numel():
            worst = torch.argsort(sim)[: empty.numel()]
            acc[empty] = x[worst]
        c = F.normalize(torch.where(acc.norm(dim=1, keepdim=True) > 0, acc, c), dim=-1)
    return c, lab


@torch.no_grad()
def align_clusters(new: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Permutation p with p[new_id] = ref_id maximising centroid cosine similarity (Hungarian)."""
    from scipy.optimize import linear_sum_assignment
    sim = (F.normalize(new, dim=-1) @ F.normalize(ref, dim=-1).t()).cpu().numpy()
    rows, cols = linear_sum_assignment(-sim)
    perm = torch.empty(new.size(0), dtype=torch.long)
    perm[torch.as_tensor(rows)] = torch.as_tensor(cols)
    return perm.to(new.device)


def estimate_num_clusters(graph, mode, slack: float = 1.0, seed: int = 0, runs: int = 1) -> int:
    """Number of clusters K: an integer, the number of reference communities ("gt") or a Louvain estimate ("auto")."""
    if isinstance(mode, int):
        k = mode
    elif mode == "gt" and graph.has_labels():
        k = max(s.num_communities() for s in graph.snapshots)
    else:
        from .data.loaders import louvain_labels
        snap = graph.snapshots[0]
        if runs <= 1:
            lab = louvain_labels(snap.edges, graph.num_nodes, seed)
        else:
            import networkx as nx
            g = nx.Graph()
            g.add_nodes_from(range(graph.num_nodes))
            g.add_edges_from(map(tuple, snap.edges))
            best_q, lab = -1.0, None
            for r in range(runs):
                comms = nx.community.louvain_communities(g, seed=r)
                q = nx.community.modularity(g, comms)
                if q > best_q:
                    best_q, lab = q, np.full(graph.num_nodes, -1, dtype=np.int64)
                    for cid, members in enumerate(comms):
                        lab[list(members)] = cid
        sizes = np.bincount(lab[snap.active & (lab >= 0)])
        k = int((sizes >= 3).sum())
        log.info(f"Louvain estimate of the number of clusters: {k}" + (f" (best of {runs} runs)" if runs > 1 else ""))
    return max(2, int(math.ceil(k * slack)))
