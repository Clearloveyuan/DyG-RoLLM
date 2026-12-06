"""Configuration system for DyG-RoLLM."""
from __future__ import annotations

import ast
import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any, List, Optional

import yaml


@dataclass
class DataConfig:
    name: str = "snapshots"
    root: str = "./data/generated/ec3k"
    cache_dir: str = "./cache"
    max_snapshots: Optional[int] = None
    temporal_path: Optional[str] = None
    temporal_num_snapshots: int = 5
    temporal_window: Optional[float] = None
    temporal_label_path: Optional[str] = None
    num_clusters: Any = "gt"
    k_estimate_runs: int = 1
    cluster_slack: float = 1.0


@dataclass
class FeatureConfig:
    spectral_dim: int = 128
    spectral_iters: int = 20
    fastrp_dim: int = 128
    fastrp_weights: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.0, 1.0])
    fastrp_self_loop: bool = True
    use_structural: bool = True
    role_input: bool = True
    role_rank_norm: bool = True
    role_ema: float = 0.7
    cc_degree_cap: int = 2000
    seed: int = 0


@dataclass
class ModelConfig:
    hidden_dim: int = 512
    role_dim: int = 128
    comm_dim: int = 384
    num_layers: int = 2
    heads: int = 8
    dropout: float = 0.2
    attn_dropout: float = 0.1
    tau_c: float = 0.1
    tau_r: float = 0.5
    prototype_noise: float = 0.01
    prior_mode: str = "paper"


@dataclass
class LossConfig:
    beta_embed: float = 1.0
    w_assign_mod: float = 1.0
    lambda1: float = 0.1
    alpha_struct: float = 1.0
    w_proto: float = 1.0
    lambda2: float = 0.2
    w_ground: float = 3.0
    w_role_temp: float = 3.0
    tau_prior: float = 0.1
    w_consist: float = 1.0
    tau_conf: float = 0.8


@dataclass
class TrainConfig:
    epochs: int = 100
    warmup_epochs: int = 10
    align_epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip: float = 5.0
    patience: int = 20
    eval_every: int = 5
    train_max_edges: Optional[int] = 2_000_000
    kmeans_iters: int = 30
    kmeans_restarts: int = 5
    seed: int = 0
    deterministic: bool = True
    device: str = "cuda"
    num_runs: int = 1
    out_dir: str = "./outputs"
    exp_name: Optional[str] = None
    save_checkpoint: bool = True


@dataclass
class LLMConfig:
    model: str = "gpt-4o"
    api_key_env: str = "OPENAI_API_KEY"
    base_url: Optional[str] = None
    base_url_env: str = "OPENAI_BASE_URL"
    reasoning_effort: Optional[str] = None
    temperature: Optional[float] = 0.3
    max_output_tokens: int = 8192
    structured_output: bool = True
    price_input: float = 2.5
    price_cached_input: float = 1.25
    price_output: float = 10.0
    budget_usd: Optional[float] = 50.0
    dry_run: bool = False
    concurrency: int = 8
    max_retries: int = 4
    timeout: float = 300.0
    cache_path: str = "~/.cache/dygrollm/llm_cache.sqlite"
    start_epoch: int = 30
    every: int = 20
    max_rounds: int = 3
    nodes_per_snapshot: int = 128
    max_nodes_per_round: int = 2000
    nodes_per_request: int = 8
    margin_threshold: float = 0.35
    max_candidates: int = 4
    rationale: str = "brief"
    final_rationale: str = "full"
    alpha: float = 0.7
    cluster_merge: str = "sim"
    cluster_merge_max: int = 3
    cluster_merge_candidates: int = 0


@dataclass
class EvalConfig:
    refine: bool = True
    refine_iters: int = 20
    refine_move_frac: float = 0.5


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def validate(self) -> None:
        m = self.model
        if m.role_dim + m.comm_dim > m.hidden_dim:
            raise ValueError("role_dim + comm_dim must be <= hidden_dim for an orthogonal split")
        if m.hidden_dim % m.heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.llm.cluster_merge not in {"sim", "off"}:
            raise ValueError(f"unknown llm.cluster_merge {self.llm.cluster_merge}")


def _merge(dc: Any, updates: dict, path: str = "") -> None:
    for key, value in updates.items():
        if not hasattr(dc, key):
            raise KeyError(f"unknown config key: {path}{key}")
        current = getattr(dc, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value, f"{path}{key}.")
        else:
            setattr(dc, key, value)


def _parse_value(text: str) -> Any:
    lowered = text.lower()
    if lowered in {"none", "null"}:
        return None
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def load_config(path: Optional[str] = None, overrides: Optional[List[str]] = None) -> Config:
    cfg = Config()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        base = raw.pop("_base_", None)
        if base:
            import os
            cfg = load_config(os.path.join(os.path.dirname(path), base))
        _merge(cfg, raw)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node: Any = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = getattr(node, p)
        if not hasattr(node, parts[-1]):
            raise KeyError(f"unknown config key: {key}")
        setattr(node, parts[-1], _parse_value(value.strip()))
    cfg.validate()
    return copy.deepcopy(cfg)
