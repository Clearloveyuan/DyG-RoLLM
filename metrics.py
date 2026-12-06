"""Evaluation metrics of the main table."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import normalized_mutual_info_score


def _contingency(pred: np.ndarray, gt: np.ndarray) -> sp.csr_matrix:
    _, p = np.unique(pred, return_inverse=True)
    _, g = np.unique(gt, return_inverse=True)
    return sp.csr_matrix((np.ones(p.size), (p, g)), shape=(p.max() + 1, g.max() + 1))


def nmi(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(normalized_mutual_info_score(gt, pred, average_method="arithmetic"))


def nf1(pred: np.ndarray, gt: np.ndarray) -> float:
    """Normalised F1 (Rossetti et al., 2016)."""
    cont = _contingency(pred, gt).toarray()
    match = cont.argmax(1)
    inter = cont[np.arange(cont.shape[0]), match]
    prec = inter / cont.sum(1)
    rec = inter / cont.sum(0)[match]
    f1 = 2 * prec * rec / (prec + rec)
    matched = np.unique(match).size
    coverage = matched / cont.shape[1]
    redundancy = cont.shape[0] / matched
    return float(f1.mean() * coverage / redundancy)


def evaluate_partition(pred: np.ndarray, snap) -> Dict[str, float]:
    idx = snap.labelled_nodes()
    if idx.size == 0:
        return {}
    return {"nmi": nmi(pred[idx], snap.labels[idx]), "nf1": nf1(pred[idx], snap.labels[idx])}


def average_metrics(per_snapshot: List[Dict[str, float]]) -> Dict[str, float]:
    keys = [k for k in ("nmi", "nf1") if any(k in d for d in per_snapshot)]
    return {k: float(np.mean([d[k] for d in per_snapshot if k in d])) for k in keys}
