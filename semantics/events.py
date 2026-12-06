"""Community evolution events (paper Sec. 4.2.3 and Appendix C)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp

EVENTS = ["birth", "death", "growth", "contraction", "split", "merge", "stable"]

EVENT_TEXT = {
    "birth": "was just born (new community)",
    "death": "dissolved in this step",
    "growth": "experienced a growth pattern",
    "contraction": "experienced a contraction pattern",
    "split": "split, losing a large block of members (and bridges) to another community",
    "merge": "merged with another community, absorbing a large block of members",
    "stable": "remained stable",
}


def detect_events(labels: np.ndarray, prev_labels: Optional[np.ndarray], active: np.ndarray,
                  prev_active: Optional[np.ndarray], gamma: np.ndarray, dgamma: np.ndarray,
                  k: int, tau_min: int = 5, flow_frac: float = 0.3) -> Dict[int, str]:
    sizes = np.bincount(labels[active], minlength=k)
    events: Dict[int, str] = {}
    if prev_labels is None:
        return {c: "stable" for c in range(k) if sizes[c] > 0}

    prev_sizes = np.bincount(prev_labels[prev_active], minlength=k)
    both = active & prev_active
    flow = sp.csr_matrix((np.ones(both.sum()), (prev_labels[both], labels[both])), shape=(k, k)).toarray()

    for c in range(k):
        s, ps = sizes[c], prev_sizes[c]
        if ps == 0 and s > tau_min:
            events[c] = "birth"
            continue
        if ps > 0 and s == 0:
            events[c] = "death"
            continue
        if s == 0:
            continue
        out = flow[c].copy()
        out[c] = 0
        if ps > 0 and out.max() >= flow_frac * ps:
            events[c] = "split"
            continue
        inc = flow[:, c].copy()
        inc[c] = 0
        if inc.max() >= flow_frac * s:
            events[c] = "merge"
            continue
        dg = dgamma[c]
        if (dg[4] > 0.3 and abs(dg[0]) < 0.1) or s > 1.2 * ps:
            events[c] = "growth"
        elif (dg[2] < -0.3 and dg[0] > 0.1) or s < 0.8 * ps:
            events[c] = "contraction"
        elif dg[3] < -0.5:
            events[c] = "split"
        elif dg[3] > 0.3:
            events[c] = "merge"
        else:
            events[c] = "stable"
    return events
