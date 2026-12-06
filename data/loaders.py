"""Dataset loaders."""
from __future__ import annotations

import hashlib
import logging
import os
import pickle
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import DynamicGraph, Snapshot, canonical_edges

log = logging.getLogger("dygrollm")

def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read().replace("\r\n", "\n").replace("\r", "\n")


def _read_int_pairs(path: str) -> np.ndarray:
    tokens = np.array(_read_text(path).split(), dtype=np.int64)
    if tokens.size % 2:
        raise ValueError(f"odd number of integers in {path}")
    return tokens.reshape(-1, 2)


def _read_comm_lists(path: str) -> Tuple[np.ndarray, np.ndarray]:
    nodes, labels = [], []
    for cid, line in enumerate(l for l in _read_text(path).split("\n") if l.strip()):
        members = np.array(line.split(), dtype=np.int64)
        nodes.append(members)
        labels.append(np.full(members.size, cid, dtype=np.int64))
    if not nodes:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(nodes), np.concatenate(labels)


def _read_comm_pairs(path: str) -> Tuple[np.ndarray, np.ndarray]:
    pairs = _read_int_pairs(path)
    return pairs[:, 0], pairs[:, 1]


def discover_snapshot_files(directory: str, prefix: str) -> List[Dict[str, str]]:
    pattern = re.compile(rf"^{re.escape(prefix)}\.t(\d+)\.(edges|comm1|comm)$")
    found: Dict[int, Dict[str, str]] = {}
    for fname in os.listdir(directory):
        m = pattern.match(fname)
        if m:
            found.setdefault(int(m.group(1)), {})[m.group(2)] = os.path.join(directory, fname)
    steps = []
    for k in sorted(found):
        if "edges" not in found[k]:
            log.warning(f"{prefix}: snapshot t{k} has no .edges file -> skipped")
            continue
        steps.append(found[k])
    if not steps:
        raise FileNotFoundError(f"no '{prefix}.tXX.edges' files in {directory}")
    return steps


def resolve_files(data_cfg) -> Tuple[str, str, str]:
    """(directory, file prefix, description) of a snapshot directory; the prefix is detected automatically."""
    directory = data_cfg.root
    prefixes = sorted({m.group(1) for f in (os.listdir(directory) if os.path.isdir(directory) else [])
                       if (m := re.match(r"^(.+)\.t\d+\.edges$", f))})
    if len(prefixes) > 1:
        raise ValueError(f"{directory} holds several sequences {prefixes}; keep one per directory")
    if not prefixes:
        raise FileNotFoundError(f"no <prefix>.tNN.edges files in {directory} "
                                f"(build the data first: bash scripts/build_datasets.sh)")
    return directory, prefixes[0], f"snapshot files in {directory}"


def load_snapshots(data_cfg) -> DynamicGraph:
    directory, prefix, desc = resolve_files(data_cfg)
    name = os.path.basename(os.path.normpath(directory))
    steps = discover_snapshot_files(directory, prefix)
    log.info(f"loading {name} ({desc}): {len(steps)} snapshots from {directory}")

    raw_edges, raw_comms = [], []
    for files in steps:
        raw_edges.append(_read_int_pairs(files["edges"]) if "edges" in files else np.zeros((0, 2), np.int64))
        if "comm1" in files:
            raw_comms.append(_read_comm_pairs(files["comm1"]))
        elif "comm" in files:
            raw_comms.append(_read_comm_lists(files["comm"]))
        else:
            raw_comms.append(None)

    all_ids = [e.ravel() for e in raw_edges] + [c[0] for c in raw_comms if c is not None]
    raw_ids = np.unique(np.concatenate(all_ids))
    n = raw_ids.size

    snapshots = []
    for t, (e_raw, comm) in enumerate(zip(raw_edges, raw_comms)):
        edges = canonical_edges(np.searchsorted(raw_ids, e_raw), n)
        active = np.zeros(n, dtype=bool)
        active[edges.ravel()] = True
        labels = None
        if comm is not None:
            idx = np.searchsorted(raw_ids, comm[0])
            _, lab = np.unique(comm[1], return_inverse=True)
            labels = np.full(n, -1, dtype=np.int64)
            labels[idx] = lab
            active[idx] = True
        snapshots.append(Snapshot(t=t, edges=edges, active=active, labels=labels))
    return DynamicGraph(name=name, num_nodes=n, raw_ids=raw_ids, snapshots=snapshots)


def _read_temporal_edges(path: str) -> np.ndarray:
    try:
        import pandas as pd
        df = pd.read_csv(path, sep=r"\s+", comment="%", header=None, engine="c",
                         usecols=[0, 1, 2], dtype=np.float64, compression="infer")
        arr = df.to_numpy()
    except ImportError:
        arr = np.loadtxt(path, comments=["%", "#"], usecols=(0, 1, 2))
    return arr


def louvain_labels(edges: np.ndarray, num_nodes: int, seed: int = 0) -> np.ndarray:
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    g.add_edges_from(map(tuple, edges))
    comms = nx.community.louvain_communities(g, seed=seed)
    labels = np.full(num_nodes, -1, dtype=np.int64)
    for cid, members in enumerate(sorted(comms, key=len, reverse=True)):
        labels[list(members)] = cid
    return labels


def temporal_bins(ts: np.ndarray, num_snapshots: int, window: Optional[float] = None) -> List[np.ndarray]:
    """Indices of the temporal edges of every snapshot, edges sorted by time."""
    order = np.argsort(ts, kind="stable")
    if window is None or window <= 1.0 / num_snapshots + 1e-12:
        return np.array_split(order, num_snapshots)
    m = len(order)
    size = int(round(min(window, 1.0) * m))
    starts = np.linspace(0, m - size, num_snapshots).round().astype(int) if num_snapshots > 1 else [0]
    return [order[s:s + size] for s in starts]


def load_temporal_edges(path: str, num_snapshots: int, label_path: Optional[str] = None,
                        name: str = "temporal", seed: int = 0, window: Optional[float] = None) -> DynamicGraph:
    log.info(f"loading temporal edge list {path}")
    arr = _read_temporal_edges(path)
    u_raw, v_raw, ts = arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64), arr[:, 2]
    raw_ids = np.unique(np.concatenate([u_raw, v_raw]))
    n = raw_ids.size
    u, v = np.searchsorted(raw_ids, u_raw), np.searchsorted(raw_ids, v_raw)

    bins = temporal_bins(ts, num_snapshots, window)
    if window:
        log.info(f"overlapping snapshots: each holds {100 * window:.0f}% of the temporal edges")

    per_snapshot = None
    if label_path:
        first = next((l for l in _read_text(label_path).split("\n") if l.strip()), "")
        if len(first.split()) == 3:
            trip = np.array(_read_text(label_path).split(), dtype=np.int64).reshape(-1, 3)
            per_snapshot = np.full((num_snapshots, n), -1, dtype=np.int64)
            ok = np.isin(trip[:, 0], raw_ids) & (trip[:, 1] >= 1) & (trip[:, 1] <= num_snapshots)
            idx = np.searchsorted(raw_ids, trip[ok, 0])
            per_snapshot[trip[ok, 1] - 1, idx] = trip[ok, 2]
            log.info(f"per-snapshot reference labels from {label_path}")
            labels_global = None
        else:
            pairs = _read_int_pairs(label_path)
            labels_global = np.full(n, -1, dtype=np.int64)
            ok = np.isin(pairs[:, 0], raw_ids)
            _, lab = np.unique(pairs[ok, 1], return_inverse=True)
            labels_global[np.searchsorted(raw_ids, pairs[ok, 0])] = lab
    else:
        log.info("no label file: computing Louvain pseudo ground truth on the aggregated graph")
        labels_global = louvain_labels(canonical_edges(np.stack([u, v], 1), n), n, seed)

    snapshots = []
    for t, idx in enumerate(bins):
        edges = canonical_edges(np.stack([u[idx], v[idx]], 1), n)
        active = np.zeros(n, dtype=bool)
        active[edges.ravel()] = True
        labels = np.where(active, labels_global if per_snapshot is None else per_snapshot[t], -1)
        snapshots.append(Snapshot(t=t, edges=edges, active=active, labels=labels))
    return DynamicGraph(name=name, num_nodes=n, raw_ids=raw_ids, snapshots=snapshots)


def _fingerprint(paths: List[str]) -> str:
    """Short hash of (name, size, mtime) of the source files."""
    h = hashlib.sha1()
    for p in sorted(paths):
        st = os.stat(p)
        h.update(f"{os.path.basename(p)}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()[:10]


def _source_files(data_cfg) -> List[str]:
    directory, prefix, _ = resolve_files(data_cfg)
    return [f for step in discover_snapshot_files(directory, prefix) for f in step.values()]


def load_dataset(data_cfg, seed: int = 0) -> DynamicGraph:
    os.makedirs(data_cfg.cache_dir, exist_ok=True)
    if data_cfg.name == "snapshots":
        files = _source_files(data_cfg)
        stem = "snapshots_" + hashlib.sha1(os.path.abspath(data_cfg.root).encode()).hexdigest()[:8]
        key = f"{stem}_{_fingerprint(files)}"
    elif data_cfg.name == "temporal":
        stem = os.path.basename(data_cfg.temporal_path or "temporal").split(".")[0]
        sources = [p for p in (data_cfg.temporal_path, data_cfg.temporal_label_path) if p]
        win = data_cfg.temporal_window
        key = (f"temporal_{stem}_T{data_cfg.temporal_num_snapshots}" + (f"_w{win:g}" if win else "")
               + f"_{_fingerprint(sources)}")
    else:
        raise KeyError(f"unknown data.name '{data_cfg.name}': use 'snapshots' (data.root = directory) "
                       f"or 'temporal' (data.temporal_path = edge list)")

    cache_file = os.path.join(data_cfg.cache_dir, f"{key}.pkl")
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as fh:
            graph = pickle.load(fh)
        log.info(f"loaded cached dataset {cache_file}")
    else:
        if data_cfg.name == "snapshots":
            graph = load_snapshots(data_cfg)
        else:
            graph = load_temporal_edges(data_cfg.temporal_path, data_cfg.temporal_num_snapshots,
                                        data_cfg.temporal_label_path, name=f"temporal_{stem}", seed=seed,
                                        window=data_cfg.temporal_window)
        with open(cache_file, "wb") as fh:
            pickle.dump(graph, fh, protocol=pickle.HIGHEST_PROTOCOL)
    graph = graph.truncate(data_cfg.max_snapshots)
    log.info(graph.summary())
    return graph
