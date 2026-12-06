"""Training / inference pipeline of DyG-RoLLM."""
from __future__ import annotations

import logging
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from . import losses as L
from .cluster_utils import align_clusters, estimate_num_clusters, spherical_kmeans
from .data.features import FeatureBuilder
from .data.graph import DynamicGraph, build_torch_snapshot
from .llm.reasoner import LLMReasoner, ReasoningResult, select_uncertain_nodes
from .metrics import average_metrics, evaluate_partition
from .models.dygrollm import DyGRoLLM
from .refine import partition_modularity, structural_refine
from .semantics.templates import build_context
from .utils import dump_json

log = logging.getLogger("dygrollm")


class Trainer:
    def __init__(self, cfg, graph: DynamicGraph, device: torch.device, run_dir: str, seed: int,
                 features: Optional[FeatureBuilder] = None):
        self.cfg, self.graph, self.device, self.run_dir, self.seed = cfg, graph, device, run_dir, seed
        self.T, self.N = len(graph), graph.num_nodes
        self.rng = np.random.default_rng(seed)

        self.reasoner = LLMReasoner(cfg.llm)
        self.targets: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
        self.reasoning_log: List[Dict[str, int]] = []
        self.anchor: Dict[int, torch.Tensor] = {}
        self.history: List[dict] = []

        t0 = time.time()
        self.fb = features if features is not None else FeatureBuilder(graph, cfg.features)
        feats = self.fb.input_features()
        self.in_dim = feats[0].shape[1]
        total_bytes = sum(f.nbytes for f in feats)
        on_gpu = device.type == "cuda" and total_bytes < 4e9
        if on_gpu:
            self.feats = [torch.from_numpy(f).to(device) for f in feats]
        elif device.type == "cuda":
            self.feats = [torch.from_numpy(f).pin_memory() for f in feats]
        else:
            self.feats = [torch.from_numpy(f) for f in feats]
        self.full_snaps = [build_torch_snapshot(s, self.N) for s in graph.snapshots]
        self.delta = [torch.from_numpy(st.volatility).to(device) for st in self.fb.stats]
        self.actives = [s.active for s in graph.snapshots]
        log.info(f"features ready ({self.in_dim} dims) in {time.time() - t0:.1f}s")

        self.K = estimate_num_clusters(graph, cfg.data.num_clusters, cfg.data.cluster_slack, seed,
                                       cfg.data.k_estimate_runs)
        log.info(f"number of clusters K = {self.K}")
        self.model = DyGRoLLM(self.in_dim, self.T, self.K, cfg.model).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.train.lr,
                                    weight_decay=cfg.train.weight_decay)
        n_params = sum(p.numel() for p in self.model.parameters())
        log.info(f"model parameters: {n_params / 1e6:.2f}M")

        self.role_feats: List[torch.Tensor] = []
        self.pi_prior: List[torch.Tensor] = []

    def _refresh_roles(self, partitions: List[np.ndarray]) -> None:
        """Measured role features, EMA-smoothed over time for persistent nodes so that the role anchor does not jitter with per-snapshot noise."""
        self.role_feats, self.pi_prior = [], []
        beta, prev = self.cfg.features.role_ema, None
        for t in range(self.T):
            rf = torch.from_numpy(self.fb.role_features(t, partitions[t])).to(self.device)
            if prev is not None and beta > 0:
                keep = torch.from_numpy(self.actives[t] & self.actives[t - 1]).to(self.device)
                rf = torch.where(keep.unsqueeze(1), beta * prev + (1 - beta) * rf, rf)
            prev = rf
            self.role_feats.append(rf)
            self.pi_prior.append(self.model.prototypes.prior_assignment(rf, self.cfg.loss.tau_prior))

    def _train_snapshot(self, t: int):
        cfg = self.cfg
        snap = self.graph.snapshots[t]
        if cfg.train.train_max_edges and snap.num_edges > cfg.train.train_max_edges:
            ts = build_torch_snapshot(snap, self.N, cfg.train.train_max_edges, self.rng)
        else:
            ts = self.full_snaps[t]
        return ts.to(self.device)

    def train_epoch(self, epoch: int, phase: str) -> Dict[str, float]:
        cfg, lc = self.cfg, self.cfg.loss
        self.model.train()
        state = self.model.encoder.init_state(self.N, self.device)
        prev_c: Optional[torch.Tensor] = None
        prev_pi: Optional[torch.Tensor] = None
        logs = defaultdict(float)
        for t in range(self.T):
            ts = self._train_snapshot(t)
            x = self.feats[t].to(self.device, non_blocking=True)
            out = self.model.forward_snapshot(t, x, ts.edge_index, ts.active, state)
            act = ts.active
            persistent = act & self._active_t(t - 1) if t > 0 else None
            terms = {}
            q_emb = L.embedding_modularity(out.z_comm, ts.und_edges)
            if phase == "warmup":
                terms["mod"] = -q_emb
            else:
                q_assign = L.modularity(out.assign, ts.und_edges)
                terms["mod"] = -(lc.w_assign_mod * q_assign + lc.beta_embed * q_emb)
                logs["Q_soft"] += q_assign.item() / self.T
                if prev_c is not None:
                    terms["temp"] = lc.lambda1 * L.temporal_smoothing_loss(
                        out.assign, prev_c, persistent, self.delta[t], lc.alpha_struct)
                if phase == "align":
                    terms["align"] = torch.nn.functional.cross_entropy(out.logits[act], self.anchor[t][act])
            if phase != "warmup":
                terms["proto"] = lc.w_proto * L.prototype_loss(out.pi, act, lc.lambda2)
                if lc.w_ground > 0:
                    terms["ground"] = lc.w_ground * L.role_grounding_loss(out.pi, self.pi_prior[t], act)
                if lc.w_role_temp > 0 and prev_pi is not None:
                    terms["role_temp"] = lc.w_role_temp * L.role_temporal_loss(
                        out.pi, prev_pi, persistent, self.delta[t], lc.alpha_struct)
            if phase != "warmup" and self.targets.get(t):
                idx, qt = self._target_tensors(t)
                lcons = L.consistency_loss(out.assign, idx, qt, lc.tau_conf)
                if lcons is not None:
                    a = L.agreement(out.assign.detach(), idx, qt, int(act.sum().item()))
                    terms["consist"] = lc.w_consist * max(0.0, 1.0 - a) * lcons
                    logs["agreement"] += a / self.T

            loss = sum(terms.values())
            if not torch.isfinite(loss):
                log.warning(f"non-finite loss at epoch {epoch}, t={t}: "
                            f"{ {k: round(v.item(), 4) for k, v in terms.items()} }")
                state, prev_c, prev_pi = out.state.detach(), out.assign.detach(), out.pi.detach()
                continue
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.train.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.train.grad_clip)
            self.opt.step()

            state = out.state.detach()
            prev_c = out.assign.detach()
            prev_pi = out.pi.detach()
            for k, v in terms.items():
                logs[k] += v.item() / self.T
            logs["loss"] += loss.item() / self.T
        return dict(logs)

    def _active_t(self, t: int) -> torch.Tensor:
        return self.full_snaps[t].active.to(self.device)

    def _target_tensors(self, t: int):
        nodes = sorted(self.targets[t])
        idx = torch.tensor(nodes, dtype=torch.long, device=self.device)
        q = torch.from_numpy(np.stack([self.targets[t][i] for i in nodes])).to(self.device)
        return idx, q

    @torch.no_grad()
    def _forward_stream(self):
        """Full-graph forward pass, one snapshot at a time (nothing is kept on the GPU)."""
        self.model.eval()
        state = self.model.encoder.init_state(self.N, self.device)
        for t in range(self.T):
            ts = self.full_snaps[t].to(self.device)
            x = self.feats[t].to(self.device, non_blocking=True)
            out = self.model.forward_snapshot(t, x, ts.edge_index, ts.active, state)
            state = out.state
            yield t, ts, out

    @torch.no_grad()
    def infer(self, probs: bool = True) -> List[dict]:
        """Hard labels and role distributions per snapshot; ``probs=True`` also returns the N x K soft assignment matrices C^t (large on 100K-node graphs, so only on demand)."""
        outs = []
        for _, _, out in self._forward_stream():
            rec = {"labels": out.assign.argmax(1).cpu().numpy(), "pi": out.pi.float().cpu().numpy()}
            if probs:
                rec["probs"] = out.assign.to(torch.float16).cpu().numpy()
            outs.append(rec)
        return outs

    @torch.no_grad()
    def init_centroids(self) -> None:
        """Centroid initialisation mu^t."""
        init = None
        for t, ts, out in self._forward_stream():
            act, edges, z = ts.active, ts.und_edges, out.z_comm
            idx = act.nonzero(as_tuple=True)[0]
            restarts = self.cfg.train.kmeans_restarts if init is None else max(self.cfg.train.kmeans_restarts // 2, 1)
            inits = ([init] if init is not None else []) + [None] * restarts
            best = (-math.inf, None)
            for r, ini in enumerate(inits):
                c, lab = spherical_kmeans(z[act], self.K, iters=self.cfg.train.kmeans_iters,
                                          init=ini, seed=self.seed * 1000 + t * 31 + r)
                if ini is None and init is not None:
                    perm = align_clusters(c, init)
                    lab = perm[lab]
                full = torch.zeros(self.N, dtype=torch.long, device=self.device)
                full[idx] = lab
                q = partition_modularity(edges, torch.where(act, full, self.K))
                if q > best[0] + (1e-3 if ini is None and init is not None else 0.0):
                    best = (q, full)
            ec = self.cfg.eval
            full = best[1]
            if ec.refine:
                full = structural_refine(edges, full, act, z, self.K, ec.refine_iters, ec.refine_move_frac,
                                         self.seed + t)
            zn = torch.nn.functional.normalize(z[idx], dim=-1)
            cent = torch.zeros(self.K, z.size(1), device=self.device).index_add_(0, full[idx], zn)
            counts = torch.bincount(full[idx], minlength=self.K)
            if init is not None:
                cent[counts == 0] = init[counts == 0]
            else:
                cent[counts == 0] = torch.randn_like(cent[counts == 0])
            cent = torch.nn.functional.normalize(cent, dim=-1)
            self.model.set_centroids(t, cent)
            init = cent
            self.anchor[t] = full
            q_init = partition_modularity(edges, torch.where(act, full, self.K))
            log.info(f"  t={t}: modularity k-means {best[0]:.4f} -> initial partition {q_init:.4f}, "
                     f"clusters used {int((counts > 0).sum())}/{self.K}")
        self._refresh_roles([a.cpu().numpy() for a in (self.anchor[t] for t in range(self.T))])
        log.info("cluster centroids initialised (k-means%s, aligned over time)"
                 % (" + structural refinement" if self.cfg.eval.refine else ""))

    def _contexts(self, outs: List[dict], labels: Optional[List[np.ndarray]] = None):
        ctxs, prev = [], None
        for t in range(self.T):
            lab = outs[t]["labels"] if labels is None else labels[t]
            snap = self.graph.snapshots[t]
            ps = self.fb.partition_stats(t, lab)
            ctx = build_context(t, self.graph.raw_ids, snap.active, lab, outs[t]["probs"], outs[t]["pi"],
                                snap.adjacency(self.N), self.fb.stats[t], ps, prev, self.K)
            ctxs.append(ctx)
            prev = ctx
        return ctxs

    def reasoning_round(self, outs: List[dict], rationale: str) -> Dict[int, List[ReasoningResult]]:
        lc = self.cfg.llm
        ctxs = self._contexts(outs)
        budget_left = lc.max_nodes_per_round
        results: Dict[int, List[ReasoningResult]] = {}
        self.targets.clear()
        t0 = time.time()
        for t, ctx in enumerate(ctxs):
            budget = min(lc.nodes_per_snapshot, max(budget_left, 0))
            nodes = select_uncertain_nodes(ctx, budget, lc.margin_threshold)
            budget_left -= len(nodes)
            res = self.reasoner.reason(ctx, list(nodes), rationale) if len(nodes) else []
            results[t] = res
            for r in res:
                self.targets[t][r.node] = r.q
        n = sum(len(v) for v in results.values())
        changed = sum(int(r.choice != outs[r.t]["labels"][r.node]) for v in results.values() for r in v)
        usage = self.reasoner.client.usage
        cost = f", LLM spend so far ${usage.cost:.2f} ({usage.calls} calls)"
        log.info(f"reasoning round: {n} nodes, {changed} reassignments suggested, {time.time() - t0:.1f}s{cost}")
        self.reasoning_log.append({"nodes": n, "reassigned": changed})
        return results

    def fuse(self, outs: List[dict], results: Dict[int, List[ReasoningResult]]) -> List[np.ndarray]:
        alpha = self.cfg.llm.alpha
        fused = []
        for t in range(self.T):
            lab = outs[t]["labels"].copy()
            for r in results.get(t, []):
                lab[r.node] = int(np.argmax(alpha * outs[t]["probs"][r.node] + (1 - alpha) * r.q))
            fused.append(lab)
        return fused

    def write_explanations(self, outs: List[dict], results: Dict[int, List[ReasoningResult]],
                           labels: List[np.ndarray]) -> None:
        """Interpretable output (Sec. 4.3.3)."""
        import json
        alpha, rows = self.cfg.llm.alpha, []
        for t, res in results.items():
            for r in res:
                k = int(labels[t][r.node])
                c, q = float(outs[t]["probs"][r.node][k]), float(r.q[k])
                rows.append({"t": t, "node": int(self.graph.raw_ids[r.node]), "community": k,
                             "gnn_community": int(outs[t]["labels"][r.node]),
                             "final_confidence": round(alpha * c + (1 - alpha) * q, 4),
                             "structural": round(c, 4), "semantic": round(q, 4),
                             "reasoner_confidence": round(float(r.confidence), 4), "source": r.source,
                             "description": r.description, "steps": r.steps})
        with open(os.path.join(self.run_dir, "explanations.jsonl"), "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        log.info(f"explanations of {len(rows)} assignments -> {os.path.join(self.run_dir, 'explanations.jsonl')}")

    @torch.no_grad()
    def cluster_merge(self, labels: List[np.ndarray]) -> List[np.ndarray]:
        """Cluster-level reasoning (llm.cluster_merge="sim"), label free."""
        ec, lc = self.cfg.eval, self.cfg.llm
        judge = self.reasoner.judge_merge
        res, n_merges = [], 0
        for t, ts, out in self._forward_stream():
            E, act, z = ts.und_edges, ts.active, out.z_comm
            src, dst = E[0], E[1]
            deg = torch.bincount(E.reshape(-1), minlength=self.N).float()
            m2 = float(deg.sum())

            def refined(l):
                r = structural_refine(E, l, act, z, self.K, ec.refine_iters, ec.refine_move_frac, self.seed + t)
                return r, partition_modularity(E, torch.where(act, r, self.K))
            lab = torch.from_numpy(labels[t]).to(self.device)
            prev = res[t - 1] if t > 0 else None
            _, q0 = refined(lab)
            accepted = False
            for _ in range(lc.cluster_merge_max):
                ids = torch.unique(lab[act]).tolist()
                pairs, sims = [], []
                if lc.cluster_merge_candidates > 0:
                    la, lb = lab[src], lab[dst]
                    keep = (la != lb) & act[src] & act[dst]
                    lo, hi = torch.minimum(la[keep], lb[keep]), torch.maximum(la[keep], lb[keep])
                    key, cnt = torch.unique(lo * (self.K + 1) + hi, return_counts=True)
                    vol = torch.zeros(self.K + 1, device=self.device).index_add_(0, torch.where(act, lab, self.K), deg)
                    ka, kb = key // (self.K + 1), key % (self.K + 1)
                    gain = 2 * cnt.float() / m2 - 2 * vol[ka] * vol[kb] / m2 ** 2
                    top = torch.argsort(gain, descending=True)[:lc.cluster_merge_candidates]
                    cand = [(int(ka[j]), int(kb[j])) for j in top.tolist()]
                else:
                    cand = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
                for a, b in cand:
                    ma, mb = (lab == a) & act, (lab == b) & act
                    na, nb = int(ma.sum()), int(mb.sum())
                    small, big = (a, b) if na < nb else (b, a)
                    mg = lab.clone(); mg[mg == small] = big
                    r, q = refined(mg)
                    between = int(((ma[src] & mb[dst]) | (mb[src] & ma[dst])).sum())
                    in_a, in_b = int((ma[src] & ma[dst]).sum()), int((mb[src] & mb[dst]).sum())
                    va, vb = float(deg[ma].sum()), float(deg[mb].sum())
                    same = None
                    if prev is not None:
                        pa, pb = prev[ma.cpu().numpy() & self.actives[t - 1]], prev[mb.cpu().numpy() & self.actives[t - 1]]
                        if pa.size >= 20 and pb.size >= 20:
                            same = bool(np.bincount(pa).argmax() == np.bincount(pb).argmax())
                    pairs.append(dict(a=int(a), b=int(b), size_a=na, size_b=nb, in_a=in_a, in_b=in_b, between=between,
                                      merge_gain=2 * between / m2 - 2 * va * vb / m2 ** 2,
                                      refined_gain=q - q0, prev_same=same))
                    sims.append((r, q))
                order = sorted(range(len(pairs)), key=lambda j: -pairs[j]["refined_gain"])[:8]
                shown = [pairs[k] for k in order]
                j = judge(t, shown, int(act.sum()), len(ids))
                if j is None:
                    break
                if shown[j]["refined_gain"] <= 1e-4:
                    log.info(f"t={t}: proposed merge rejected (refined_gain {shown[j]['refined_gain']:+.5f} <= 0)")
                    break
                lab, q0 = sims[order[j]]
                accepted = True
                n_merges += 1
            res.append((lab if accepted else torch.from_numpy(labels[t]).to(self.device)).cpu().numpy())
        log.info(f"cluster-level reasoning: {n_merges} merges accepted over {self.T} snapshots")
        return res

    def refine(self, labels: List[np.ndarray]) -> List[np.ndarray]:
        """Structural refinement of the fused partition (see ``refine.structural_refine``)."""
        ec = self.cfg.eval
        res = []
        for t, ts, out in self._forward_stream():
            lab = torch.from_numpy(labels[t]).to(self.device)
            lab = structural_refine(ts.und_edges, lab, ts.active, out.z_comm, self.K, ec.refine_iters,
                                    ec.refine_move_frac, self.seed + t)
            res.append(lab.cpu().numpy())
        return res

    def evaluate(self, labels: List[np.ndarray]) -> Dict[str, object]:
        per = [evaluate_partition(labels[t], self.graph.snapshots[t]) for t in range(self.T)]
        return {"per_snapshot": per, "mean": average_metrics(per)}

    def selection_score(self, labels: List[np.ndarray]) -> float:
        """Label-free model selection."""
        qs = []
        for t in range(self.T):
            ts = self.full_snaps[t]
            lab = torch.from_numpy(labels[t])
            qs.append(partition_modularity(ts.und_edges, torch.where(ts.active, lab, self.K)))
        return float(np.mean(qs))

    def fit(self) -> Dict[str, object]:
        cfg = self.cfg
        tc, lc = cfg.train, cfg.llm
        schedule = sorted(lc.start_epoch + j * lc.every for j in range(lc.max_rounds))
        schedule = [e for e in schedule if tc.warmup_epochs + tc.align_epochs <= e < tc.epochs]
        llm_epochs = schedule
        select_from = schedule[-1] if schedule else tc.warmup_epochs + tc.align_epochs
        best_score, best_state, bad = -math.inf, None, 0
        start = time.time()

        for epoch in range(tc.epochs):
            if epoch == tc.warmup_epochs:
                self.init_centroids()
            phase = ("warmup" if epoch < tc.warmup_epochs else
                     "align" if epoch < tc.warmup_epochs + tc.align_epochs else "main")

            if epoch in llm_epochs:
                outs = self.infer()
                self.reasoning_round(outs, lc.rationale)
                self._refresh_roles([o["labels"] for o in outs])
                del outs

            t0 = time.time()
            logs = self.train_epoch(epoch, phase)
            msg = " ".join(f"{k}={v:.4f}" for k, v in logs.items())
            log.info(f"[{phase}] epoch {epoch:03d} ({time.time() - t0:.1f}s) {msg}")

            if phase != "warmup" and ((epoch + 1) % tc.eval_every == 0 or epoch == tc.epochs - 1):
                labels = [o["labels"] for o in self.infer(probs=False)]
                score = self.selection_score(labels)
                ev = self.evaluate(labels)["mean"]
                self.history.append({"epoch": epoch, "selection_modularity": score, **ev})
                sup = f" | nmi={ev['nmi']:.4f} nf1={ev['nf1']:.4f}" if "nmi" in ev else ""
                log.info(f"  eval epoch {epoch:03d}: modularity={score:.4f}{sup}")
                if epoch < select_from:
                    continue
                if score > best_score + 1e-4:
                    best_score, bad = score, 0
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                else:
                    bad += tc.eval_every
                    if bad >= tc.patience:
                        log.info(f"early stopping at epoch {epoch}")
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        train_time = time.time() - start
        if tc.save_checkpoint:
            torch.save({"model": self.model.state_dict(), "K": self.K, "config": cfg.to_dict()},
                       os.path.join(self.run_dir, "best.pt"))
        return self.finalize(train_time)

    def finalize(self, train_time: float) -> Dict[str, object]:
        """Final assignment (Eq. 18) + structural refinement, evaluated with NMI / NF1."""
        cfg = self.cfg
        outs = self.infer()
        labels = [o["labels"] for o in outs]
        stages = {"gnn": self.evaluate(labels)["mean"]}
        results = self.reasoning_round(outs, cfg.llm.final_rationale)
        labels = self.fuse(outs, results)
        stages["fused"] = self.evaluate(labels)["mean"]
        self.write_explanations(outs, results, labels)
        if cfg.llm.cluster_merge != "off":
            labels = self.cluster_merge(labels)
            stages["merged"] = self.evaluate(labels)["mean"]
        if cfg.eval.refine:
            del outs
            labels = self.refine(labels)
        metrics = self.evaluate(labels)
        mean = metrics["mean"]
        if mean:
            for name, m in stages.items():
                log.info(f"  stage {name:6s}: NMI={m['nmi']:.4f}  NF1={m['nf1']:.4f}")
            log.info(f"FINAL  NMI={mean['nmi']:.4f}  NF1={mean['nf1']:.4f}")
        else:
            log.warning("no ground-truth labels: NMI / NF1 cannot be computed")

        np.savez_compressed(os.path.join(self.run_dir, "predictions.npz"), raw_ids=self.graph.raw_ids,
                            **{f"t{t}": labels[t] for t in range(self.T)},
                            **{f"active{t}": self.graph.snapshots[t].active for t in range(self.T)})
        usage = self.reasoner.client.usage
        summary = {
            "dataset": self.graph.name, "seed": self.seed, "K": self.K, "train_time_s": train_time,
            "nmi": mean.get("nmi"), "nf1": mean.get("nf1"), "stages": stages,
            "per_snapshot": metrics["per_snapshot"], "history": self.history,
            "llm_usage": usage.as_dict(),
            "reasoning_rounds": self.reasoning_log,
        }
        dump_json(summary, os.path.join(self.run_dir, "results.json"))
        return summary
