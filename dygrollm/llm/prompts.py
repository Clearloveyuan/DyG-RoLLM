"""Prompts and the structured-output schema for hierarchical LLM reasoning (Sec. 4.3)."""
from __future__ import annotations

import copy
from typing import Dict, List

ROLE_DEFINITIONS = """\
Node roles (soft distributions; a node can mix roles):
- Leader: high-centrality hub maintaining a stable core set of internal connections.
- Contributor: moderate connectivity, consistently present, mostly intra-community links.
- Wanderer: weakly connected boundary node, low clustering, high migration potential.
- Connector: inter-community bridge, high betweenness / participation, low internal clustering.
- Newcomer: recently joined node with volatile connections and fast-changing metrics."""

EVENT_DEFINITIONS = """\
Community evolution events: birth, death, growth (newcomer influx with stable leadership),
contraction (wanderer exodus, leadership concentration), split (loss of bridges / members to
another community), merge (absorbs another community, connector increase), stable."""

COT_STEPS = """\
Reason through these five steps for EVERY node before assigning probabilities:
Step 1 - Role-Community Compatibility: does the node's role mix fit each candidate's composition?
Step 2 - Supply-Demand Balance: which candidate lacks / has a surplus of the node's primary role?
Step 3 - Evolution-Role Alignment: does the node's role trajectory match the candidate's event?
Step 4 - Structural Feasibility: compare edges_to, fraction and modularity_gain across candidates.
          A node normally belongs where its modularity_gain is clearly highest; override this only
          with strong, explicit role/evolution evidence.
Step 5 - Temporal Consistency: prefer the previous community (member_at_t-1) unless the
          structural evidence for moving is clear; consider migration cost."""

RANKED_RULES = """\
Rules:
- Use ONLY the numbers given in the input. Never invent counts, sizes or nodes.
- Communities you may assign to are exactly the listed candidates of that node.
- Candidates are listed by modularity_gain (rank 1 = highest); the order says nothing else.
- Probabilities over a node's candidates must sum to 1. confidence = the probability of your
  chosen community; make it high (> 0.8) when that community's modularity_gain is clearly the
  highest, and low when the top gains are close."""


def system_prompt() -> str:
    intro = ("You are an expert in dynamic network analysis and community detection. For each node "
             "below, decide which of its candidate communities it belongs to in this snapshot, and "
             "return calibrated probabilities with faithful, verifiable justifications.")
    return "\n\n".join([intro, ROLE_DEFINITIONS, EVENT_DEFINITIONS, COT_STEPS, RANKED_RULES])


RATIONALE_HINT = {
    "none": "Leave every step string empty (\"\").",
    "brief": "Keep every step to at most 20 words.",
    "full": "Write every step as 1-2 precise sentences citing the numbers you used.",
}


def user_prompt(t: int, global_info: str, node_blocks: List[str], rationale: str) -> str:
    return (f"Snapshot t={t}. {global_info}\n\n"
            + "\n\n".join(node_blocks)
            + f"\n\nReturn one entry per node in the same order. {RATIONALE_HINT[rationale]}")


def node_block(name: str, description: Dict[str, str], table: str) -> str:
    lines = [f"### Node {name}"]
    for level in ("node", "community", "evolution"):
        if description.get(level):
            lines.append(f"{level.capitalize()}-level: {description[level]}")
    lines.append("Candidate communities:")
    lines.append(table)
    return "\n".join(lines)


_STEP_KEYS = ["compatibility", "supply_demand", "evolution", "structural", "temporal"]

_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assignments"],
    "properties": {
        "assignments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["node", "probs", "confidence", "steps"],
                "properties": {
                    "node": {"type": "string"},
                    "probs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["community", "p"],
                            "properties": {"community": {"type": "string"}, "p": {"type": "number"}},
                        },
                    },
                    "confidence": {"type": "number"},
                    "steps": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": _STEP_KEYS,
                        "properties": {k: {"type": "string"} for k in _STEP_KEYS},
                    },
                },
            },
        }
    },
}


def response_schema() -> dict:
    return copy.deepcopy(_SCHEMA)


STEP_KEYS = _STEP_KEYS


MERGE_SYSTEM = """\
You audit a clustering of one snapshot of a dynamic graph. A clustering method has a fixed number of cluster
slots; a common error is that one real community is split over two clusters while two other communities share
one cluster. Merging the two halves frees a slot, which a structural refinement then uses to separate the
mixed cluster. You are shown candidate cluster pairs with structural and temporal evidence and decide which
ONE pair (if any) should be merged into one community.

Evidence per pair:
- refined_gain: change of the snapshot's modularity when the pair is merged and the partition is then refined
  (positive = the graph structure prefers the merge; this is the most reliable signal).
- merge_gain: modularity change of merging the two clusters as they are (before refinement).
- edges_between, internal edges and sizes of both clusters.
- prev_same: whether most members of both clusters were in the same community in the previous snapshot.

Scale: modularity changes are small numbers. refined_gain is typically between +0.0001 and +0.01; ANY positive
refined_gain means the graph structure as a whole prefers the merged-and-refined partition, even if the value
looks tiny. A negative or zero refined_gain means the structure does not support the merge.

Several communities of one snapshot can be split, so you may be asked again after a merge; decide one pair
per question.

Few edges_between is NOT evidence against a merge: often one of the two clusters is small or loosely
connected (few internal edges) and merging it simply frees its slot, which the refinement then reuses to
separate a mixed community. refined_gain already measures the effect AFTER this refinement.

Rules: merge the pair with the largest positive refined_gain. Answer "none" only if no pair has a positive
refined_gain."""

MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "merge": {"type": "string", "description": "pair id such as P1, or none"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["merge", "confidence", "reason"],
    "additionalProperties": False,
}


def merge_user_prompt(t: int, n_nodes: int, n_clusters: int, pair_lines: List[str]) -> str:
    return (f"Snapshot {t + 1}: {n_nodes} nodes in {n_clusters} clusters.\nCandidate pairs:\n" + "\n".join(pair_lines)
            + "\n\nWhich pair should be merged? Answer with JSON {\"merge\": \"P<k>\" or \"none\", "
              "\"confidence\": 0-1, \"reason\": one sentence}.")


def merge_schema() -> dict:
    return copy.deepcopy(MERGE_SCHEMA)
