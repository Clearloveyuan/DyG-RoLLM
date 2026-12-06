"""Hierarchical LLM reasoning (Sec. 4.3) and the uncertainty-driven node selection."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..models.prototypes import ROLE_NAMES
from ..semantics.templates import SnapshotContext, candidate_table, describe
from . import prompts
from .client import LLMClient, LLMRequest, extract_json

log = logging.getLogger("dygrollm")


@dataclass
class ReasoningResult:
    t: int
    node: int
    candidates: List[int]
    q: np.ndarray
    confidence: float
    steps: Dict[str, str]
    description: Dict[str, str] = field(default_factory=dict)
    source: str = "llm"

    @property
    def choice(self) -> int:
        return int(np.argmax(self.q))


def select_uncertain_nodes(ctx: SnapshotContext, budget: int, margin_thr: float,
                           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    act = np.flatnonzero(ctx.active & (ctx.degree > 0))
    if act.size == 0 or budget <= 0:
        return np.zeros(0, dtype=np.int64)
    p = ctx.probs[act]
    top2 = np.partition(p, -2, axis=1)[:, -2:] if p.shape[1] > 1 else np.concatenate([np.zeros_like(p), p], 1)
    margin = top2[:, 1] - top2[:, 0]
    most_linked = np.asarray(ctx.kic[act].argmax(axis=1)).ravel()
    disagree = most_linked != ctx.labels[act]
    score = (1.0 - margin) + disagree.astype(np.float64)
    pool = (margin < margin_thr) | disagree
    cand = act[pool]
    order = np.argsort(-score[pool], kind="stable")
    return cand[order[:budget]]


def single_candidate(ctx: SnapshotContext, i: int, k: int, k_total: int) -> ReasoningResult:
    """A node linked to one community only."""
    q = np.zeros(k_total, dtype=np.float32)
    q[k] = 1.0
    ev = ctx.evidence(i, k)
    return ReasoningResult(
        t=ctx.t, node=i, candidates=[k], q=q, confidence=1.0,
        steps={"structural": f"All {ev['edges_to']} links of the node go to {ctx.comm_name(k)}, "
                             f"the only community it is connected to."},
        description=describe(ctx, i), source="single_candidate")


class LLMReasoner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.client = LLMClient(cfg)
        self.client.preflight()

    def _global_info(self, ctx: SnapshotContext) -> str:
        n_comm = int((ctx.sizes > 0).sum())
        info = f"The snapshot has {int(ctx.active.sum())} nodes in {n_comm} non-empty communities."
        info += " Network-wide role shares: " + ", ".join(
            f"{r} {g:.0%}" for r, g in zip(ROLE_NAMES, ctx.global_gamma)) + "."
        return info

    def reason(self, ctx: SnapshotContext, nodes: List[int], rationale: str = "brief") -> List[ReasoningResult]:
        system = prompts.system_prompt()
        schema = prompts.response_schema()
        info = self._global_info(ctx)
        k_total = ctx.probs.shape[1]

        per_node, trivial = {}, []
        for i in nodes:
            cands = ctx.candidates(int(i), self.cfg.max_candidates)
            if len(cands) == 1:
                trivial.append((int(i), cands[0]))
            elif cands:
                desc = describe(ctx, int(i))
                per_node[int(i)] = (cands, desc,
                                    prompts.node_block(ctx.node_name(int(i)), desc,
                                                       candidate_table(ctx, int(i), cands)))
        ids = list(per_node)
        size = self.cfg.nodes_per_request if rationale != "full" else max(1, self.cfg.nodes_per_request // 2)
        chunks = [ids[j: j + size] for j in range(0, len(ids), size)]
        requests = [LLMRequest(system, prompts.user_prompt(ctx.t, info, [per_node[i][2] for i in ch], rationale),
                               schema, num_items=len(ch), rationale=rationale) for ch in chunks]
        texts = self.client.batch(requests)

        results, failed = [], 0
        for ch, text in zip(chunks, texts):
            parsed = extract_json(text) if text else None
            by_name = {}
            if parsed:
                for a in parsed.get("assignments", []):
                    by_name[str(a.get("node", "")).strip().lstrip("#").replace("Node ", "")] = a
            for i in ch:
                a = by_name.get(ctx.node_name(i))
                res = self._to_result(ctx, i, per_node[i][0], per_node[i][1], a, k_total) if a else None
                if res is None:
                    failed += 1
                else:
                    results.append(res)
        if failed:
            log.info(f"t={ctx.t}: no usable answer for {failed} nodes; they keep the GNN assignment (Q = C)")
        results += [single_candidate(ctx, i, k, k_total) for i, k in trivial]
        return results

    def judge_merge(self, t: int, pairs: List[dict], n_nodes: int, n_clusters: int) -> Optional[int]:
        """Cluster-level reasoning."""
        if not pairs:
            return None
        lines = []
        for j, p in enumerate(pairs, 1):
            prev = {True: "yes", False: "no", None: "unknown"}[p["prev_same"]]
            lines.append(f"- P{j}: C{p['a'] + 1} (size {p['size_a']}, internal edges {p['in_a']}) + "
                         f"C{p['b'] + 1} (size {p['size_b']}, internal edges {p['in_b']}): edges_between {p['between']}, "
                         f"merge_gain {p['merge_gain']:+.4f}, refined_gain {p['refined_gain']:+.4f}, prev_same {prev}")
        req = LLMRequest(prompts.MERGE_SYSTEM, prompts.merge_user_prompt(t, n_nodes, n_clusters, lines),
                         prompts.merge_schema(), schema_name="cluster_merge", num_items=1, rationale="brief")
        text = self.client.complete(req)
        parsed = extract_json(text) if text else None
        if not parsed or "merge" not in parsed:
            log.info(f"t={t}: no usable cluster-level answer; no merge")
            return None
        choice = str(parsed["merge"]).strip().upper()
        if choice.startswith("P") and choice[1:].isdigit() and 1 <= int(choice[1:]) <= len(pairs):
            j = int(choice[1:]) - 1
            log.info(f"t={t}: LLM merges C{pairs[j]['a'] + 1}+C{pairs[j]['b'] + 1} "
                     f"(refined_gain {pairs[j]['refined_gain']:+.4f}): {str(parsed.get('reason', ''))[:160]}")
            return j
        return None

    @staticmethod
    def _to_result(ctx, i, cands, desc, a, k_total) -> Optional[ReasoningResult]:
        name_to_k = {ctx.comm_name(k): k for k in cands}
        q = np.zeros(k_total, dtype=np.float32)
        for item in a.get("probs", []):
            k = name_to_k.get(str(item.get("community", "")).strip())
            if k is not None:
                q[k] += max(float(item.get("p", 0.0)), 0.0)
        if q.sum() <= 0:
            return None
        q /= q.sum()
        conf = float(np.clip(a.get("confidence", q.max()), 0.0, 1.0))
        return ReasoningResult(t=ctx.t, node=i, candidates=cands, q=q, confidence=min(conf, float(q.max())),
                               steps=a.get("steps", {}), description=desc, source="llm")
