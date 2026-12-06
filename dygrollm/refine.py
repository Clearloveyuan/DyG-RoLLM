"""Structural refinement of a partition (GPU friendly)."""
from __future__ import annotations

import torch


@torch.no_grad()
def refine_partition(und_edges: torch.Tensor, labels: torch.Tensor, active: torch.Tensor,
                     num_clusters: int, iters: int = 20, move_frac: float = 0.5,
                     seed: int = 0) -> torch.Tensor:
    """Local moving on the given partition; cluster ids are preserved (a cluster may become empty)."""
    device = labels.device
    n, k = labels.numel(), num_clusters
    if und_edges.numel() == 0:
        return labels
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lab = labels.clone()
    src = torch.cat([und_edges[:, 0], und_edges[:, 1]])
    dst = torch.cat([und_edges[:, 1], und_edges[:, 0]])
    deg = torch.zeros(n, device=device).index_add_(0, src, torch.ones_like(src, dtype=torch.float))
    m2 = deg.sum()
    adj = torch.sparse_coo_tensor(torch.stack([src, dst]), torch.ones_like(src, dtype=torch.float),
                                  (n, n), check_invariants=False).coalesce()
    rows = torch.arange(n, device=device)
    for _ in range(iters):
        onehot = torch.zeros(n, k, device=device)
        onehot[rows, lab] = 1.0
        kic = torch.sparse.mm(adj, onehot)
        vol = (deg.unsqueeze(1) * onehot).sum(0)
        gain = kic - deg.unsqueeze(1) * (vol.unsqueeze(0) - deg.unsqueeze(1) * onehot) / m2
        del onehot
        gain = torch.where(kic > 0, gain, torch.full_like(gain, float("-inf")))
        del kic
        own_gain = gain.gather(1, lab.unsqueeze(1)).squeeze(1)
        own_gain = torch.where(torch.isinf(own_gain), torch.zeros_like(own_gain), own_gain)
        best_gain, best = gain.max(1)
        del gain
        improve = active & (best_gain > own_gain + 1e-9) & (best != lab)
        if improve.sum() == 0:
            break
        cand = improve.nonzero(as_tuple=True)[0]
        keep = torch.rand(cand.numel(), generator=gen).to(device) < move_frac
        lab[cand[keep]] = best[cand[keep]]
    return lab


@torch.no_grad()
def partition_modularity(und_edges: torch.Tensor, labels: torch.Tensor) -> float:
    m = und_edges.size(0)
    if m == 0:
        return 0.0
    n = labels.numel()
    k = int(labels.max()) + 1
    deg = torch.zeros(n, device=labels.device).index_add_(
        0, und_edges.reshape(-1), torch.ones(2 * m, device=labels.device))
    same = labels[und_edges[:, 0]] == labels[und_edges[:, 1]]
    vol = torch.zeros(k, device=labels.device).index_add_(0, labels, deg)
    return float(same.sum() / m - (vol ** 2).sum() / (4 * m * m))


@torch.no_grad()
def _two_means(z: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Spherical 2-means; only used as the starting point of ``_bisect``."""
    z = torch.nn.functional.normalize(z, dim=-1)
    a = z[0]
    b = z[torch.argmin(z @ a)]
    for _ in range(iters):
        lab = (z @ b > z @ a).long()
        if lab.sum() == 0 or lab.sum() == lab.numel():
            break
        a = torch.nn.functional.normalize(z[lab == 0].mean(0), dim=0)
        b = torch.nn.functional.normalize(z[lab == 1].mean(0), dim=0)
    return (z @ b > z @ a).long()


@torch.no_grad()
def _bisect(su: torch.Tensor, sv: torch.Tensor, n: int, init: torch.Tensor, sweeps: int = 20) -> torch.Tensor:
    """Two-way modularity local moving inside one cluster's induced subgraph."""
    side = init.clone().float()
    if side.sum() == 0 or side.sum() == n:
        side = (torch.arange(n, device=su.device) % 2).float()
    d = torch.zeros(n, device=su.device).index_add_(0, su, torch.ones_like(su, dtype=torch.float))
    d.index_add_(0, sv, torch.ones_like(sv, dtype=torch.float))
    m2 = d.sum()
    if m2 == 0:
        return side.long()
    parity = torch.arange(n, device=su.device) % 2
    quiet = 0
    for sweep in range(sweeps):
        k1 = torch.zeros(n, device=su.device).index_add_(0, su, side[sv]).index_add_(0, sv, side[su])
        vol1 = (d * side).sum()
        g1 = k1 - d * (vol1 - d * side) / m2
        g0 = (d - k1) - d * ((m2 - vol1) - d * (1 - side)) / m2
        want = (g1 > g0).float()
        change = (want != side) & (parity == sweep % 2)
        if not bool(change.any()):
            quiet += 1
            if quiet == 2:
                break
            continue
        quiet = 0
        side[change] = want[change]
    return side.long()


@torch.no_grad()
def split_merged_clusters(und_edges: torch.Tensor, labels: torch.Tensor, active: torch.Tensor,
                          z: torch.Tensor, num_clusters: int, min_size: int = 4) -> torch.Tensor:
    """Use empty cluster slots to split clusters that actually contain two communities."""
    m = und_edges.size(0)
    if m == 0:
        return labels
    device = labels.device
    n, k = labels.numel(), num_clusters
    sizes = torch.bincount(labels[active], minlength=k)
    empty = (sizes == 0).nonzero(as_tuple=True)[0]
    if empty.numel() == 0:
        return labels
    labels = labels.clone()
    u, v = und_edges[:, 0], und_edges[:, 1]
    deg = torch.zeros(n, device=device).index_add_(0, und_edges.reshape(-1), torch.ones(2 * m, device=device))
    act_idx = active.nonzero(as_tuple=True)[0]
    node_order = act_idx[torch.argsort(labels[act_idx], stable=True)]
    node_ptr = torch.cat([sizes.new_zeros(1), torch.cumsum(sizes, 0)]).tolist()
    intra = labels[u] == labels[v]
    eu, ev, el = u[intra], v[intra], labels[u][intra]
    e_order = torch.argsort(el, stable=True)
    eu, ev = eu[e_order], ev[e_order]
    e_ptr = torch.cat([sizes.new_zeros(1), torch.cumsum(torch.bincount(el, minlength=k), 0)]).tolist()
    pos = torch.zeros(n, dtype=torch.long, device=device)

    proposals = []
    for c in (sizes >= 2 * min_size).nonzero(as_tuple=True)[0].tolist():
        idx = node_order[node_ptr[c]: node_ptr[c + 1]]
        pos[idx] = torch.arange(idx.numel(), device=device)
        su, sv = pos[eu[e_ptr[c]: e_ptr[c + 1]]], pos[ev[e_ptr[c]: e_ptr[c + 1]]]
        side = _bisect(su, sv, idx.numel(), _two_means(z[idx]))
        n_b = int(side.sum())
        if min(n_b, idx.numel() - n_b) < min_size:
            continue
        e_ab = float((side[su] != side[sv]).sum())
        vol_b = float(deg[idx[side == 1]].sum())
        vol_a = float(deg[idx].sum()) - vol_b
        gain = -e_ab / m + vol_a * vol_b / (2.0 * m * m)
        if gain > 0:
            proposals.append((gain, idx[side == 1]))
    proposals.sort(key=lambda g: -g[0])
    for slot, (_, members) in zip(empty.tolist(), proposals):
        labels[members] = slot
    return labels


@torch.no_grad()
def structural_refine(und_edges: torch.Tensor, labels: torch.Tensor, active: torch.Tensor,
                      z: torch.Tensor, num_clusters: int, iters: int = 20, move_frac: float = 0.5,
                      seed: int = 0, rounds: int = 3) -> torch.Tensor:
    """Alternate local moving and merged-cluster splitting until the partition is stable."""
    lab = refine_partition(und_edges, labels, active, num_clusters, iters, move_frac, seed)
    for r in range(rounds):
        split = split_merged_clusters(und_edges, lab, active, z, num_clusters)
        if bool((split == lab).all()):
            break
        lab = refine_partition(und_edges, split, active, num_clusters, iters, move_frac, seed + 1 + r)
    return lab
