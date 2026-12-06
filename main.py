#!/usr/bin/env python
"""DyG-RoLLM entry point."""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from dygrollm.config import load_config
from dygrollm.data import FeatureBuilder, load_dataset
from dygrollm.trainer import Trainer
from dygrollm.utils import dump_json, get_device, get_logger, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="DyG-RoLLM: Node Role-Guided LLMs for Dynamic Graph Clustering")
    ap.add_argument("--config", type=str, default=None, help="YAML config file")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config fields, e.g. train.epochs=50 llm.budget_usd=20")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    exp = cfg.train.exp_name or f"{cfg.data.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = os.path.join(cfg.train.out_dir, exp)
    logger = get_logger(out_dir)
    dump_json(cfg.to_dict(), os.path.join(out_dir, "config.json"))
    logger.info(f"experiment directory: {out_dir}")

    device = get_device(cfg.train.device)
    graph = load_dataset(cfg.data, seed=cfg.train.seed)

    features = FeatureBuilder(graph, cfg.features)
    summaries = []
    for r in range(cfg.train.num_runs):
        seed = cfg.train.seed + r
        set_seed(seed, cfg.train.deterministic)
        run_dir = os.path.join(out_dir, f"run{r}_seed{seed}")
        os.makedirs(run_dir, exist_ok=True)
        logger.info(f"========== run {r + 1}/{cfg.train.num_runs} (seed {seed}) ==========")
        summaries.append(Trainer(cfg, graph, device, run_dir, seed, features).fit())

    agg = {}
    for m in ("nmi", "nf1"):
        vals = [s[m] for s in summaries if s.get(m) is not None]
        if vals:
            agg[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "runs": vals}
    from dygrollm.llm import client as llm_client
    if llm_client._GLOBAL_USAGE is not None:
        agg["llm_usage_total"] = llm_client._GLOBAL_USAGE.as_dict()
        u = agg["llm_usage_total"]
        if u["skipped_budget"] or u["failures"]:
            logger.warning(f"{u['skipped_budget']} LLM requests skipped (budget cap) and {u['failures']} failed; "
                           f"their nodes kept the GNN assignment. Raise llm.budget_usd / check the errors above "
                           f"and rerun (answers already received are cached).")
    dump_json(agg, os.path.join(out_dir, "summary.json"))
    logger.info("========== summary ==========")
    if "nmi" in agg:
        logger.info(f"{graph.name}: NMI = {100 * agg['nmi']['mean']:.2f} ± {100 * agg['nmi']['std']:.2f}   "
                    f"NF1 = {100 * agg['nf1']['mean']:.2f} ± {100 * agg['nf1']['std']:.2f}   "
                    f"({len(summaries)} runs)")
    if "llm_usage_total" in agg:
        logger.info(f"LLM usage: {agg['llm_usage_total']}")


if __name__ == "__main__":
    main()
