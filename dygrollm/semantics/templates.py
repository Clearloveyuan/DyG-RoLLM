"""Role-semantic alignment."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp

from ..models.prototypes import ROLE_NAMES
from .events import EVENT_TEXT, detect_events

ROLE_FUNCTION = {
    "Leader": "a critical hub of its community",
    "Contributor": "an active core member",
    "Wanderer": "a loosely attached boundary member",
    "Connector": "a bridge between communities",
    "Newcomer": "a recent entrant whose position is still forming",
}
COMMUNITY_TYPE = {
    "Leader": "hierarchical core",
    "Contributor": "cohesive, contributor-dense",
    "Wanderer": "loose, peripheral",
    "Connector": "bridging, inter-community",
    "Newcomer": "emerging",
}


@dataclass
class SnapshotContext:
    t: int
    raw_ids: np.ndarray
    active: np.ndarray
    labels: np.ndarray
    probs: np.ndarray
    pi: np.ndarray
    gamma: np.ndarray
    dgamma: np.ndarray
    sizes: np.ndarray
    prev_sizes: Optional[np.ndarray]
    events: Dict[int, str]
    kic: sp.csr_matrix
    degree: np.ndarray
    clustering: np.ndarray
    participation: np.ndarray
    two_m: float
    vol: np.ndarray
    prev_labels: Optional[np.ndarray]
    prev_pi: Optional[np.ndarray]
    role_counts: np.ndarray
    global_gamma: np.ndarray = field(default_factory=lambda: np.full(5, 0.2))
    role_threshold: float = 0.2

    def node_name(self, i: int) -> str:
        return f"v{int(self.raw_ids[i])}"

    @staticmethod
    def comm_name(k: int) -> str:
        return f"C{int(k)}"

    def top_roles(self, i: int) -> List[tuple]:
        order = np.argsort(-self.pi[i])
        out = [(ROLE_NAMES[order[0]], float(self.pi[i, order[0]]))]
        for r in order[1:]:
            if self.pi[i, r] > self.role_threshold:
                out.append((ROLE_NAMES[r], float(self.pi[i, r])))
        return out

    def community_type(self, k: int) -> str:
        """Mapping rules of Appendix D."""
        g = self.gamma[k]
        if g[0] > 0.3:
            return COMMUNITY_TYPE["Leader"]
        if g[3] > 0.3:
            return COMMUNITY_TYPE["Connector"]
        if g[2] > 0.5:
            return COMMUNITY_TYPE["Wanderer"]
        ratio = g / np.maximum(self.global_gamma, 1e-6)
        return COMMUNITY_TYPE[ROLE_NAMES[int(np.argmax(ratio))]]

    def candidates(self, i: int, max_candidates: int) -> List[int]:
        """Current community + the most linked communities (+ GNN choices with >= 1 link)."""
        row = self.kic.getrow(i)
        linked = [int(c) for c in row.indices[np.argsort(-row.data)]]
        has_link = set(linked)
        top_gnn = [int(c) for c in np.argsort(-self.probs[i])[:max_candidates] if int(c) in has_link]
        cands: List[int] = []
        for c in [int(self.labels[i])] + linked[:max_candidates] + top_gnn:
            if c not in cands and self.sizes[c] > 0:
                cands.append(c)
        return cands[:max_candidates]

    def evidence(self, i: int, k: int) -> Dict[str, float]:
        kic = float(self.kic[i, k])
        d = max(float(self.degree[i]), 1.0)
        expected = d * self.vol[k] / max(self.two_m, 1.0)
        prev = None
        if self.prev_labels is not None and self.prev_labels[i] >= 0:
            prev = bool(self.prev_labels[i] == k)
        return {
            "edges_to": int(kic),
            "fraction_to": round(kic / d, 3),
            "expected_edges": round(expected, 2),
            "modularity_gain": round((kic - expected) / d, 3),
            "community_size": int(self.sizes[k]),
            "gnn_prob": round(float(self.probs[i, k]), 3),
            "prev_member": prev,
        }


def build_context(t: int, raw_ids: np.ndarray, active: np.ndarray, labels: np.ndarray,
                  probs: np.ndarray, pi: np.ndarray, adj: sp.csr_matrix, stats, part_stats,
                  prev: Optional["SnapshotContext"], num_clusters: int,
                  role_threshold: float = 0.2) -> SnapshotContext:
    k = num_clusters
    lab = np.where(active, labels, 0)
    onehot = sp.csr_matrix((np.ones(lab.size, np.float32), (np.arange(lab.size), lab)), shape=(lab.size, k))
    kic = (adj @ onehot).tocsr()
    sizes = np.bincount(labels[active], minlength=k)
    gamma = np.zeros((k, pi.shape[1]), dtype=np.float32)
    np.add.at(gamma, labels[active], pi[active])
    gamma = gamma / np.maximum(sizes[:, None], 1)
    if prev is not None:
        dgamma = np.where((sizes[:, None] > 0) & (prev.sizes[:, None] > 0), gamma - prev.gamma, 0.0)
    else:
        dgamma = np.zeros_like(gamma)
    deg = stats.degree
    vol = np.asarray(onehot.T @ deg).ravel()
    role_counts = np.zeros((k, pi.shape[1]), dtype=np.int64)
    np.add.at(role_counts, (labels[active], pi[active].argmax(1)), 1)
    events = detect_events(labels, prev.labels if prev else None, active,
                           prev.active if prev else None, gamma, dgamma, k)
    return SnapshotContext(
        t=t, raw_ids=raw_ids, active=active, labels=labels, probs=probs, pi=pi,
        gamma=gamma, dgamma=dgamma, sizes=sizes, prev_sizes=prev.sizes if prev else None,
        events=events, kic=kic, degree=deg, clustering=stats.clustering,
        participation=part_stats["participation"], two_m=float(deg.sum()), vol=vol,
        prev_labels=np.where(prev.active, prev.labels, -1) if prev else None,
        prev_pi=prev.pi if prev else None, role_counts=role_counts,
        global_gamma=pi[active].mean(0) if active.any() else np.full(pi.shape[1], 0.2),
        role_threshold=role_threshold,
    )


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def composition_text(gamma_k: np.ndarray) -> str:
    return ", ".join(f"{_pct(g)} {r}s" for r, g in zip(ROLE_NAMES, gamma_k))


def node_level(ctx: SnapshotContext, i: int) -> str:
    roles = ctx.top_roles(i)
    primary = f"dominant {roles[0][0]} characteristics ({_pct(roles[0][1])})"
    secondary = ""
    if len(roles) > 1:
        secondary = " with secondary " + ", ".join(f"{r} traits ({_pct(p)})" for r, p in roles[1:])
    return (f"Node {ctx.node_name(i)} exhibits {primary}{secondary}. It maintains "
            f"{int(ctx.degree[i])} connections (clustering coefficient {ctx.clustering[i]:.2f}, "
            f"participation/bridging coefficient {ctx.participation[i]:.2f}), serving as "
            f"{ROLE_FUNCTION[roles[0][0]]} in the network structure.")


def community_level(ctx: SnapshotContext, i: int, k: Optional[int] = None) -> str:
    k = int(ctx.labels[i]) if k is None else k
    role = ctx.top_roles(i)[0][0]
    ridx = ROLE_NAMES.index(role)
    n_same = int(ctx.role_counts[k, ridx]) - int(ctx.labels[i] == k and ctx.pi[i].argmax() == ridx)
    return (f"Node {ctx.node_name(i)} belongs to Community {ctx.comm_name(k)} ({int(ctx.sizes[k])} members) "
            f"with composition [{composition_text(ctx.gamma[k])}]. As a {role} in this "
            f"{ctx.community_type(k)} community, {ctx.node_name(i)} coordinates with "
            f"{max(n_same, 0)} other {role}s and has {int(ctx.kic[i, k])} of its "
            f"{int(ctx.degree[i])} links inside it.")


def evolution_level(ctx: SnapshotContext, i: int, k: Optional[int] = None) -> str:
    k = int(ctx.labels[i]) if k is None else k
    if ctx.prev_sizes is None:
        return f"Snapshot {ctx.t} is the first observation; no evolution history is available."
    ev = ctx.events.get(k, "stable")
    dg = ctx.dgamma[k]
    j = int(np.argmax(np.abs(dg)))
    direction = "influx" if dg[j] >= 0 else "outflow"
    text = (f"Over the past timestep, community {ctx.comm_name(k)} {EVENT_TEXT[ev]} "
            f"(size {int(ctx.prev_sizes[k])} -> {int(ctx.sizes[k])}) with the largest composition change "
            f"being a {_pct(abs(dg[j]))} {ROLE_NAMES[j]} {direction}.")
    if ctx.prev_pi is not None and ctx.prev_labels is not None and ctx.prev_labels[i] >= 0:
        r = ctx.top_roles(i)[0][0]
        ridx = ROLE_NAMES.index(r)
        moved = "stayed in" if ctx.prev_labels[i] == k else f"moved from {ctx.comm_name(ctx.prev_labels[i])} to"
        text += (f" Node {ctx.node_name(i)} {moved} {ctx.comm_name(k)}; its {r} confidence evolved from "
                 f"{_pct(ctx.prev_pi[i, ridx])} to {_pct(ctx.pi[i, ridx])}.")
    else:
        text += f" Node {ctx.node_name(i)} is newly observed in this snapshot."
    return text


def describe(ctx: SnapshotContext, i: int) -> Dict[str, str]:
    """T(pi_i, gamma, Delta gamma, G, C, Theta) -> three-level description."""
    return {"node": node_level(ctx, i), "community": community_level(ctx, i),
            "evolution": evolution_level(ctx, i)}


def candidate_table(ctx: SnapshotContext, i: int, cands: List[int]) -> str:
    """Evidence table of the candidates of node i, sorted by modularity_gain with an explicit rank."""
    ev = {k: ctx.evidence(i, k) for k in cands}
    lines = []
    for rank, k in enumerate(sorted(cands, key=lambda k: -ev[k]["modularity_gain"]), 1):
        e = ev[k]
        prev = {True: "yes", False: "no", None: "n/a"}[e["prev_member"]]
        lines.append(f"- rank {rank}: {ctx.comm_name(k)}: modularity_gain {e['modularity_gain']:+.3f}, "
                     f"edges_to={e['edges_to']} (fraction {e['fraction_to']:.2f}, null-model expectation "
                     f"{e['expected_edges']:.1f}), size={e['community_size']}, member_at_t-1={prev}; "
                     f"composition=[{composition_text(ctx.gamma[k])}]; event={ctx.events.get(k, 'stable')}")
    return "\n".join(lines)
