"""Node features."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

from .graph import DynamicGraph

log = logging.getLogger("dygrollm")

def pagerank(adj: sp.csr_matrix, active: np.ndarray, damping: float = 0.85,
             iters: int = 50, tol: float = 1e-8) -> np.ndarray:
    deg = np.asarray(adj.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    pt = (sp.diags(inv) @ adj).T.tocsr()
    n_act = max(int(active.sum()), 1)
    tele = active.astype(np.float64) / n_act
    pr = tele.copy()
    dangling = active & (deg == 0)
    for _ in range(iters):
        new = damping * (pt @ pr + pr[dangling].sum() * tele) + (1 - damping) * tele
        if np.abs(new - pr).sum() < tol:
            pr = new
            break
        pr = new
    return pr.astype(np.float32)


def clustering_coefficient(adj: sp.csr_matrix, degree_cap: int = 2000,
                           budget: float = 3e7) -> np.ndarray:
    """Exact local clustering coefficient in row chunks (memory bounded)."""
    n = adj.shape[0]
    deg = np.asarray(adj.sum(1)).ravel()
    cost = adj @ deg
    rows = np.flatnonzero((deg >= 2) & (deg <= degree_cap))
    tri = np.zeros(n, dtype=np.float64)
    start = 0
    csum = np.cumsum(cost[rows])
    while start < rows.size:
        base = csum[start - 1] if start > 0 else 0.0
        end = int(np.searchsorted(csum, base + budget, side="right"))
        end = max(end, start + 1)
        chunk = rows[start:end]
        sub = adj[chunk]
        tri[chunk] = np.asarray((sub @ adj).multiply(sub).sum(1)).ravel() / 2.0
        start = end
    denom = deg * (deg - 1) / 2.0
    return np.divide(tri, denom, out=np.zeros(n), where=denom > 0).astype(np.float32)


def percentile_rank(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    if mask.sum() > 1:
        out[mask] = ((rankdata(x[mask], method="average") - 1) / (mask.sum() - 1)).astype(np.float32)
    return out


def _row_l2(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def fastrp_projection(num_nodes: int, dim: int, seed: int, s: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.random((num_nodes, dim), dtype=np.float32)
    proj = np.zeros((num_nodes, dim), dtype=np.float32)
    p = 1.0 / (2 * s)
    proj[u < p] = np.sqrt(s)
    proj[u > 1 - p] = -np.sqrt(s)
    return proj


def fastrp(adj: sp.csr_matrix, active: np.ndarray, proj: np.ndarray,
           weights: List[float], self_loop: bool = True) -> np.ndarray:
    a = adj + sp.diags(active.astype(np.float32)) if self_loop else adj
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    p = sp.diags(inv.astype(np.float32)) @ a
    cur = proj * active[:, None]
    out = np.zeros_like(proj)
    for w in weights:
        cur = _row_l2(p @ cur)
        if w:
            out += w * cur
    return (_row_l2(out) * active[:, None]).astype(np.float32)


def spectral_subspace(adj: sp.csr_matrix, active: np.ndarray, y0: np.ndarray,
                      iters: int = 20, qr_every: int = 2) -> np.ndarray:
    """Leading eigen-subspace of D^-1/2 (A + I) D^-1/2 on the active nodes."""
    n, r = y0.shape
    idx = np.flatnonzero(active)
    out = np.zeros((n, r), dtype=np.float32)
    if idx.size <= r:
        return out
    a = adj[idx][:, idx] + sp.identity(idx.size, dtype=np.float32, format="csr")
    dinv = 1.0 / np.sqrt(np.asarray(a.sum(1)).ravel())
    p = sp.diags(dinv) @ a @ sp.diags(dinv)
    y = y0[idx].astype(np.float64)
    for i in range(iters):
        y = p @ y
        if (i + 1) % qr_every == 0 or i == iters - 1:
            y, _ = np.linalg.qr(y)
    w, v = np.linalg.eigh(y.T @ (p @ y))
    order = np.argsort(-w)
    out[idx] = ((y @ v[:, order]) * np.clip(w[order], 0.0, None)).astype(np.float32)
    return out


def procrustes_align(x: np.ndarray, ref: np.ndarray, common: np.ndarray) -> np.ndarray:
    """Rotate ``x`` by the orthogonal R minimising ||x[common] R - ref[common]||_F."""
    if common.sum() < x.shape[1]:
        return x
    u, _, vt = np.linalg.svd(x[common].T.astype(np.float64) @ ref[common].astype(np.float64))
    return (x @ (u @ vt)).astype(np.float32)


@dataclass
class SnapshotStats:
    degree: np.ndarray
    pagerank: np.ndarray
    clustering: np.ndarray
    volatility: np.ndarray
    stability: np.ndarray
    newness: np.ndarray
    present_since: np.ndarray


class FeatureBuilder:
    def __init__(self, graph: DynamicGraph, cfg):
        self.graph = graph
        self.cfg = cfg
        self.n = graph.num_nodes
        self.stats: List[SnapshotStats] = []
        self._inputs: Optional[List[np.ndarray]] = None
        self._compute_stats()

    def _compute_stats(self) -> None:
        n = self.n
        first_seen = np.full(n, -1, dtype=np.int64)
        present_count = np.zeros(n, dtype=np.float32)
        prev_adj: Optional[sp.csr_matrix] = None
        for t, snap in enumerate(self.graph.snapshots):
            adj = snap.adjacency(n)
            act = snap.active
            deg = np.asarray(adj.sum(1)).ravel().astype(np.float32)
            pr = pagerank(adj, act)
            cc = clustering_coefficient(adj, self.cfg.cc_degree_cap)

            if prev_adj is None:
                vol = np.zeros(n, dtype=np.float32)
            else:
                diff = np.asarray(abs(adj - prev_adj).sum(1)).ravel()
                den = deg + np.asarray(prev_adj.sum(1)).ravel()
                vol = np.divide(diff, den, out=np.zeros(n), where=den > 0).astype(np.float32)

            new_mask = act & (first_seen < 0)
            first_seen[new_mask] = t
            present_count += act
            stab = (present_count / (t + 1)) * (1.0 - vol)
            newness = np.zeros(n, dtype=np.float32)
            if t > 0:
                newness[act & (first_seen == t)] = 1.0
                newness[act & (first_seen == t - 1)] = 0.5
            self.stats.append(SnapshotStats(deg, pr, cc, vol, (stab * act).astype(np.float32),
                                            newness, first_seen.copy()))
            prev_adj = adj

    def input_features(self) -> List[np.ndarray]:
        """x^t for every snapshot (computed once; deterministic given ``features.seed``)."""
        if self._inputs is None:
            self._inputs = self._build_inputs()
        return self._inputs

    def _build_inputs(self) -> List[np.ndarray]:
        cfg = self.cfg
        proj = fastrp_projection(self.n, cfg.fastrp_dim, cfg.seed)
        y0 = np.random.default_rng(cfg.seed + 1).standard_normal((self.n, cfg.spectral_dim)).astype(np.float32) \
            if cfg.spectral_dim > 0 else None
        feats, prev_spec, prev_act = [], None, None
        for t, snap in enumerate(self.graph.snapshots):
            act = snap.active
            parts = []
            if y0 is not None:
                spec = spectral_subspace(snap.adjacency(self.n), act, y0, cfg.spectral_iters)
                if prev_spec is not None:
                    spec = procrustes_align(spec, prev_spec, act & prev_act)
                prev_spec, prev_act = spec, act
                parts.append(_row_l2(spec) * act[:, None])
            if cfg.fastrp_dim > 0:
                parts.append(fastrp(snap.adjacency(self.n), act, proj, cfg.fastrp_weights, cfg.fastrp_self_loop))
            if cfg.use_structural:
                st = self.stats[t]
                logd = np.log1p(st.degree)
                mu, sd = logd[act].mean() if act.any() else 0.0, logd[act].std() + 1e-6 if act.any() else 1.0
                logpr = np.log(st.pagerank * max(act.sum(), 1) + 1e-12)
                pmu, psd = (logpr[act].mean(), logpr[act].std() + 1e-6) if act.any() else (0.0, 1.0)
                struct = np.stack([(logd - mu) / sd, (logpr - pmu) / psd, st.clustering], 1)
                parts.append((struct * act[:, None]).astype(np.float32))
            if cfg.role_input:
                st = self.stats[t]
                present = (st.stability / np.maximum(1.0 - st.volatility, 1e-6)).clip(0, 1)
                role_in = np.stack([percentile_rank(st.degree, act), percentile_rank(st.pagerank, act),
                                    percentile_rank(st.clustering, act), st.volatility,
                                    percentile_rank(st.volatility, act) if t > 0 else st.volatility,
                                    present, st.newness], 1)
                parts.append((role_in * act[:, None]).astype(np.float32))
            feats.append(np.concatenate(parts, 1).astype(np.float32))
        return feats

    def partition_stats(self, t: int, partition: np.ndarray) -> Dict[str, np.ndarray]:
        """Participation coefficient and intra-community density for a hard partition."""
        snap = self.graph.snapshots[t]
        adj = snap.adjacency(self.n)
        act = snap.active
        k = int(partition.max()) + 1 if partition.size else 1
        lab = np.where(act, partition, 0)
        onehot = sp.csr_matrix((np.ones(self.n, dtype=np.float32), (np.arange(self.n), lab)),
                               shape=(self.n, k))
        kic = (adj @ onehot).tocsr()
        deg = self.stats[t].degree
        sq = np.asarray(kic.multiply(kic).sum(1)).ravel()
        part = 1.0 - np.divide(sq, deg ** 2, out=np.ones(self.n), where=deg > 0)
        own = np.asarray(kic[np.arange(self.n), lab]).ravel()
        intra = np.divide(own, deg, out=np.zeros(self.n), where=deg > 0)
        return {"participation": (part * act).astype(np.float32),
                "intra_density": (intra * act).astype(np.float32),
                "kic": kic}

    def role_features(self, t: int, partition: np.ndarray) -> np.ndarray:
        st = self.stats[t]
        act = self.graph.snapshots[t].active
        ps = self.partition_stats(t, partition)
        if self.cfg.role_rank_norm:
            vol = percentile_rank(st.volatility, act) if t > 0 else st.volatility
            cc = percentile_rank(st.clustering, act)
            present = (st.stability / np.maximum(1.0 - st.volatility, 1e-6)).clip(0, 1)
            stab = present * (1.0 - vol)
        else:
            vol, cc, stab = st.volatility, st.clustering, st.stability
        feats = np.stack([
            percentile_rank(st.degree, act),
            np.clip(ps["participation"], 0, 1),
            percentile_rank(st.pagerank, act),
            cc,
            ps["intra_density"],
            vol,
            stab,
            st.newness,
        ], 1).astype(np.float32)
        return feats * act[:, None]
