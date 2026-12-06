"""Core containers for dynamic graphs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import scipy.sparse as sp
import torch


def canonical_edges(edges: np.ndarray, num_nodes: int) -> np.ndarray:
    """Undirected, de-duplicated, self-loop free edge list with u < v."""
    if edges.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    u = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    v = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    keep = u != v
    key = np.unique(u[keep] * num_nodes + v[keep])
    return np.stack([key // num_nodes, key % num_nodes], axis=1)


@dataclass
class Snapshot:
    t: int
    edges: np.ndarray
    active: np.ndarray
    labels: Optional[np.ndarray] = None
    _adj: Optional[sp.csr_matrix] = field(default=None, repr=False)

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[0])

    def adjacency(self, num_nodes: int) -> sp.csr_matrix:
        """Symmetric binary CSR adjacency in the global index space (cached)."""
        if self._adj is None or self._adj.shape[0] != num_nodes:
            u, v = self.edges[:, 0], self.edges[:, 1]
            data = np.ones(2 * len(u), dtype=np.float32)
            self._adj = sp.csr_matrix(
                (data, (np.concatenate([u, v]), np.concatenate([v, u]))),
                shape=(num_nodes, num_nodes),
            )
        return self._adj

    def degree(self, num_nodes: int) -> np.ndarray:
        return np.asarray(self.adjacency(num_nodes).sum(1)).ravel()

    def labelled_nodes(self) -> np.ndarray:
        if self.labels is None:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero((self.labels >= 0) & self.active)

    def num_communities(self) -> int:
        if self.labels is None:
            return 0
        lab = self.labels[self.active & (self.labels >= 0)]
        return int(np.unique(lab).size)


@dataclass
class DynamicGraph:
    name: str
    num_nodes: int
    raw_ids: np.ndarray
    snapshots: List[Snapshot]

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, t: int) -> Snapshot:
        return self.snapshots[t]

    def truncate(self, max_snapshots: Optional[int]) -> "DynamicGraph":
        if max_snapshots is None or max_snapshots >= len(self.snapshots):
            return self
        return DynamicGraph(self.name, self.num_nodes, self.raw_ids, self.snapshots[:max_snapshots])

    def has_labels(self) -> bool:
        return all(s.labels is not None for s in self.snapshots)

    def summary(self) -> str:
        n_act = [int(s.active.sum()) for s in self.snapshots]
        n_e = [s.num_edges for s in self.snapshots]
        n_c = [s.num_communities() for s in self.snapshots]
        return (f"{self.name}: T={len(self)} | N_total={self.num_nodes} | "
                f"active nodes {min(n_act)}-{max(n_act)} | edges {min(n_e)}-{max(n_e)} | "
                f"communities {min(n_c)}-{max(n_c)}")


@dataclass
class TorchSnapshot:
    """Directed (both directions) edge index with self loops, sorted by (dst, src)."""
    edge_index: torch.Tensor
    und_edges: torch.Tensor
    active: torch.Tensor
    degree: torch.Tensor
    num_nodes: int

    def to(self, device: torch.device, non_blocking: bool = True) -> "TorchSnapshot":
        return TorchSnapshot(
            self.edge_index.to(device, non_blocking=non_blocking),
            self.und_edges.to(device, non_blocking=non_blocking),
            self.active.to(device, non_blocking=non_blocking),
            self.degree.to(device, non_blocking=non_blocking),
            self.num_nodes,
        )


def build_torch_snapshot(snap: Snapshot, num_nodes: int,
                         max_edges: Optional[int] = None,
                         rng: Optional[np.random.Generator] = None) -> TorchSnapshot:
    edges = snap.edges
    if max_edges is not None and edges.shape[0] > max_edges:
        rng = rng or np.random.default_rng()
        edges = edges[rng.choice(edges.shape[0], max_edges, replace=False)]
    u, v = edges[:, 0], edges[:, 1]
    act = np.flatnonzero(snap.active)
    src = np.concatenate([u, v, act])
    dst = np.concatenate([v, u, act])
    order = np.lexsort((src, dst))
    ei = torch.from_numpy(np.stack([src[order], dst[order]]).astype(np.int64))
    deg = np.bincount(np.concatenate([u, v]), minlength=num_nodes).astype(np.float32)
    return TorchSnapshot(
        edge_index=ei,
        und_edges=torch.from_numpy(edges.astype(np.int64)),
        active=torch.from_numpy(snap.active.copy()),
        degree=torch.from_numpy(deg),
        num_nodes=num_nodes,
    )
