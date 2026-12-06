#!/usr/bin/env python
"""Build the Wikipedia dataset (SNAP wiki-Elec) used in the experiments."""
from __future__ import annotations

import argparse
import calendar
import gzip
import os
import shutil
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dygrollm.data.loaders import temporal_bins

URL = "https://snap.stanford.edu/data/wikiElec.ElecBs3.txt.gz"
REAL = os.path.join(ROOT, "data", "real")


def download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"using existing {dest}")
        return
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest + ".part"
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    os.replace(tmp, dest)


def parse_wiki_elec(path: str):
    """wikiElec.ElecBs3.txt(.gz) -> list of (voter, candidate, unix time)."""
    def ts(text):
        text = text.strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return calendar.timegm(time.strptime(text, fmt))
            except ValueError:
                pass
        return None

    latest = calendar.timegm((2008, 12, 31, 0, 0, 0, 0, 0, 0))
    rows, cand, close, n_votes, n_missing = [], None, None, 0, 0
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            tag = parts[0].strip()
            if tag == "E":
                cand, close = None, None
            elif tag == "T" and len(parts) > 1:
                close = ts(parts[1])
                if close is not None and close > latest:
                    close = None
            elif tag == "U" and len(parts) > 1:
                cand = parts[1].strip()
            elif tag == "N" and len(parts) > 1:
                nominator = parts[1].strip()
                if cand and nominator != cand and close is not None:
                    rows.append((nominator, cand, close))
            elif tag == "V" and len(parts) > 3 and cand:
                voter, t = parts[2].strip(), ts(parts[3])
                if t is not None and t > latest:
                    t = None
                if t is None:
                    t, n_missing = close, n_missing + 1
                if t is not None and voter != cand:
                    rows.append((voter, cand, t))
                    n_votes += 1
    print(f"wiki-Elec: {n_votes} votes ({n_missing} without a valid own time -> election time) "
          f"+ nominations -> {len(rows)} timestamped edges")
    return rows


def write_edge_list(rows, out: str) -> None:
    """Numeric "u v t" lines sorted by time (stable), self loops removed."""
    parsed = []
    for u, v, t in rows:
        try:
            parsed.append((int(float(u)), int(float(v)), float(t)))
        except ValueError:
            continue
    a = np.array(parsed, dtype=np.float64)
    u, v, t = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2]
    keep = u != v
    u, v, t = u[keep], v[keep], t[keep]
    order = np.argsort(t, kind="stable")
    u, v, t = u[order], v[order], t[order]
    np.savetxt(out, np.c_[u, v, t], fmt=["%d", "%d", "%.0f"])
    print(f"{out}: {len(np.unique(np.r_[u, v]))} nodes, {len(u)} temporal edges")


def louvain_best(pairs: np.ndarray, restarts: int):
    import networkx as nx
    g = nx.Graph()
    g.add_edges_from(map(tuple, pairs.tolist()))
    best_q, best = -1.0, None
    for r in range(restarts):
        comms = nx.community.louvain_communities(g, seed=r)
        q = nx.community.modularity(g, comms)
        if q > best_q:
            best_q, best = q, comms
    best = sorted(best, key=len, reverse=True)
    return {v: c for c, m in enumerate(best) for v in m}, best_q


def largest_component(pairs: np.ndarray) -> set:
    import networkx as nx
    g = nx.Graph()
    g.add_edges_from(map(tuple, pairs.tolist()))
    return set(max(nx.connected_components(g), key=len))


def build_snapshots(src: str, name: str, snapshots: int, window: float, restarts: int) -> None:
    a = np.loadtxt(src, dtype=np.float64)
    uv, t = a[:, :2].astype(np.int64), a[:, 2]
    keep = uv[:, 0] != uv[:, 1]
    uv, t = uv[keep], t[keep]
    n_all = len(np.unique(uv))
    edge_file = os.path.join(REAL, f"{name}.txt")
    label_file = os.path.join(REAL, f"{name}.snap.labels")
    np.savetxt(edge_file, np.c_[uv, t], fmt="%d")
    with open(label_file, "w") as fh:
        for j, idx in enumerate(temporal_bins(t, snapshots, window), 1):
            pairs = np.unique(np.sort(uv[idx], 1), axis=0)
            pairs = pairs[pairs[:, 0] != pairs[:, 1]]
            ref, q = louvain_best(pairs, restarts)
            scored = sorted(largest_component(pairs))
            fh.writelines(f"{v} {j} {ref[v]}\n" for v in scored)
            n_ref = len({ref[v] for v in scored})
            print(f"snapshot {j}: {len(np.unique(pairs))} nodes ({100 * len(np.unique(pairs)) / n_all:.0f}%), "
                  f"{len(pairs)} edges, {len(scored)} labelled (largest component), {n_ref} reference "
                  f"communities, Q = {q:.3f}")
    print(f"written {edge_file}\n        {label_file}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", help="an already downloaded wikiElec.ElecBs3.txt(.gz)")
    ap.add_argument("--snapshots", type=int, default=5)
    ap.add_argument("--window", type=float, default=0.4, help="share of the temporal edges per snapshot")
    ap.add_argument("--restarts", type=int, default=10, help="Louvain runs for the reference labels")
    ap.add_argument("--name", default="wp_T5_w4_g")
    args = ap.parse_args()

    os.makedirs(os.path.join(REAL, "raw"), exist_ok=True)
    edges = os.path.join(REAL, "wikipedia.txt")
    if not os.path.exists(edges):
        archive = args.archive or os.path.join(REAL, "raw", os.path.basename(URL))
        if not args.archive:
            try:
                download(URL, archive)
            except Exception as exc:
                sys.exit(f"download failed ({exc}); fetch {URL} by hand and rerun with --archive <file>")
        write_edge_list(parse_wiki_elec(archive), edges)
    else:
        print(f"using existing {edges}")
    build_snapshots(edges, args.name, args.snapshots, args.window, args.restarts)


if __name__ == "__main__":
    main()
