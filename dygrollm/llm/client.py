"""OpenAI-compatible LLM client (Responses API) with caching, retries, concurrency and a cost cap."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

log = logging.getLogger("dygrollm")


@dataclass
class LLMRequest:
    system: str
    user: str
    schema: Optional[dict] = None
    schema_name: str = "community_assignment"
    num_items: int = 1
    rationale: str = "brief"


@dataclass
class LLMUsage:
    """Token accounting and cost guard."""
    price_in: float = 2.5
    price_cached: float = 1.25
    price_out: float = 10.0
    budget: Optional[float] = None
    calls: int = 0
    cached: int = 0
    failures: int = 0
    skipped_budget: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def cost(self) -> float:
        fresh = self.input_tokens - self.cached_input_tokens
        return (fresh * self.price_in + self.cached_input_tokens * self.price_cached
                + self.output_tokens * self.price_out) / 1e6

    def over_budget(self) -> bool:
        return self.budget is not None and self.cost >= self.budget

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("calls", "cached", "failures", "skipped_budget", "input_tokens",
                                             "cached_input_tokens", "output_tokens", "reasoning_tokens")}
        d["cost_usd"] = round(self.cost, 4)
        return d


_GLOBAL_USAGE: Optional[LLMUsage] = None


def global_usage(cfg) -> LLMUsage:
    global _GLOBAL_USAGE
    if _GLOBAL_USAGE is None:
        _GLOBAL_USAGE = LLMUsage(cfg.price_input, cfg.price_cached_input, cfg.price_output, cfg.budget_usd)
    return _GLOBAL_USAGE


def approx_tokens(text: str) -> int:
    """~3.5 characters per token for these number-heavy English prompts (o200k tokenizer)."""
    return int(len(text) / 3.5) + 1


LOCAL_CACHE_DIR = os.path.expanduser("~/.cache/dygrollm")


class ResponseCache:
    """Thread-safe key-value cache (prompt hash -> raw text) on local disk (sqlite)."""

    def __init__(self, path: str):
        self.lock = threading.Lock()
        self.conn: Optional[sqlite3.Connection] = None
        self.mem: dict = {}
        path = os.path.expanduser(path)
        fallback = os.path.join(LOCAL_CACHE_DIR, os.path.basename(path) or "llm_cache.sqlite")
        for candidate in dict.fromkeys([path, fallback]):
            try:
                os.makedirs(os.path.dirname(candidate) or ".", exist_ok=True)
                conn = sqlite3.connect(candidate, check_same_thread=False, timeout=10)
                conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
                conn.commit()
                self.conn, self.path = conn, candidate
                if candidate != path:
                    log.warning(f"LLM cache: '{path}' unusable (network filesystem?), using {candidate}")
                return
            except (sqlite3.OperationalError, OSError) as exc:
                log.warning(f"LLM cache: cannot open {candidate}: {exc}")
        self.path = None
        log.warning("LLM cache: falling back to in-memory cache")

    def get(self, key: str) -> Optional[str]:
        with self.lock:
            if self.conn is None:
                return self.mem.get(key)
            try:
                row = self.conn.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
                return row[0] if row else None
            except sqlite3.OperationalError:
                return self.mem.get(key)

    def put(self, key: str, value: str) -> None:
        with self.lock:
            self.mem[key] = value
            if self.conn is None:
                return
            try:
                self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))
                self.conn.commit()
            except sqlite3.OperationalError as exc:
                log.warning(f"LLM cache write failed ({exc}); keeping entry in memory")


def extract_json(text: str) -> Optional[dict]:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_dotenv(names=(".env",)) -> None:
    """Minimal .env loader (KEY=VALUE or `export KEY=VALUE`); real environment variables take precedence."""
    for base in dict.fromkeys([os.getcwd(), PROJECT_ROOT]):
        for name in names:
            path = os.path.join(base, name)
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, val = line.removeprefix("export ").partition("=")
                    os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_PREFLIGHT_OK = False


class TruncatedOutput(Exception):
    pass


class LLMClient:
    def __init__(self, cfg):
        from openai import OpenAI

        self.cfg = cfg
        load_dotenv()
        api_key = os.environ.get(cfg.api_key_env)
        if not api_key and not cfg.dry_run:
            raise RuntimeError(f"${cfg.api_key_env} is not set (export it or put it in .env, see .env.example)")
        base_url = cfg.base_url or os.environ.get(cfg.base_url_env) or None
        self.client = OpenAI(base_url=base_url, api_key=api_key or "dry-run",
                             timeout=cfg.timeout, max_retries=0)
        self.base_url = base_url or "https://api.openai.com/v1"
        self.cache = ResponseCache(cfg.cache_path)
        self.usage = global_usage(cfg)
        self._structured_ok = cfg.structured_output
        self._budget_warned = False
        if cfg.dry_run:
            log.warning("llm.dry_run=true: NO API calls; token usage and cost are estimated only, "
                        "and the reasoning stage has no effect on the result")

    def preflight(self) -> None:
        """One tiny request before training starts."""
        global _PREFLIGHT_OK
        if _PREFLIGHT_OK or self.cfg.dry_run:
            return
        import openai
        kwargs = dict(model=self.cfg.model, input="Reply with the single word: ready", max_output_tokens=16)
        if self.cfg.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.cfg.reasoning_effort}
            kwargs["max_output_tokens"] = 512
        try:
            self.client.responses.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise RuntimeError(f"authentication failed (check ${self.cfg.api_key_env} / .env): {exc}") from exc
        except openai.NotFoundError as exc:
            raise RuntimeError(f"model '{self.cfg.model}' not found at {self.base_url}: {exc}") from exc
        except openai.APIConnectionError as exc:
            raise RuntimeError(f"cannot reach {self.base_url}: {exc}") from exc
        except openai.BadRequestError as exc:
            log.warning(f"LLM preflight returned a bad-request error (continuing): {exc}")
        _PREFLIGHT_OK = True
        log.info(f"LLM preflight ok: {self.cfg.model} @ {self.base_url}")

    def _key(self, req: LLMRequest) -> str:
        blob = json.dumps([self.cfg.model, self.cfg.reasoning_effort, self.cfg.temperature, req.system, req.user,
                           req.schema is not None], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _max_tokens(self, req: LLMRequest) -> int:
        per_item = {"none": 150, "brief": 450, "full": 900}.get(req.rationale, 900)
        reasoning = 2000 if self.cfg.reasoning_effort else 0
        return min(self.cfg.max_output_tokens, per_item * req.num_items + 300 + reasoning)

    def _call(self, req: LLMRequest) -> str:
        kwargs = dict(model=self.cfg.model, instructions=req.system, input=req.user,
                      max_output_tokens=self._max_tokens(req))
        if self.cfg.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.cfg.reasoning_effort}
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        if req.schema is not None and self._structured_ok:
            kwargs["text"] = {"format": {"type": "json_schema", "name": req.schema_name,
                                         "schema": req.schema, "strict": True}}
        elif req.schema is not None:
            kwargs["input"] = req.user + "\n\nRespond with a single JSON object only."
        resp = self.client.responses.create(**kwargs)
        usage = getattr(resp, "usage", None)
        with self.usage.lock:
            self.usage.calls += 1
            if usage is not None:
                self.usage.input_tokens += getattr(usage, "input_tokens", 0) or 0
                self.usage.output_tokens += getattr(usage, "output_tokens", 0) or 0
                in_det = getattr(usage, "input_tokens_details", None)
                out_det = getattr(usage, "output_tokens_details", None)
                self.usage.cached_input_tokens += getattr(in_det, "cached_tokens", 0) or 0
                self.usage.reasoning_tokens += getattr(out_det, "reasoning_tokens", 0) or 0
        if getattr(resp, "status", None) == "incomplete":
            raise TruncatedOutput(str(getattr(resp, "incomplete_details", "")))
        return resp.output_text

    def _dry_run(self, req: LLMRequest) -> None:
        per_item = {"none": 60, "brief": 260, "full": 420}.get(req.rationale, 420)
        with self.usage.lock:
            self.usage.calls += 1
            self.usage.input_tokens += approx_tokens(req.system) + approx_tokens(req.user) + \
                (approx_tokens(json.dumps(req.schema)) if req.schema else 0)
            self.usage.output_tokens += per_item * req.num_items + 30
        return None

    def complete(self, req: LLMRequest) -> Optional[str]:
        """Raw response text, or None if the request was skipped (budget, dry run) or failed."""
        key = self._key(req)
        cached = self.cache.get(key)
        if cached is not None:
            with self.usage.lock:
                self.usage.cached += 1
            return cached
        if self.usage.over_budget():
            with self.usage.lock:
                self.usage.skipped_budget += 1
                if not self._budget_warned:
                    log.warning(f"LLM budget of ${self.usage.budget:.2f} reached (spent ${self.usage.cost:.2f}); "
                                f"the remaining nodes keep the GNN assignment (Q = C)")
                    self._budget_warned = True
            return None
        if self.cfg.dry_run:
            return self._dry_run(req)
        import openai

        delay, bad_outputs = 2.0, 0
        for attempt in range(self.cfg.max_retries):
            try:
                text = self._call(req)
                if req.schema is not None and extract_json(text) is None:
                    raise ValueError("unparsable JSON")
                self.cache.put(key, text)
                return text
            except TruncatedOutput as exc:
                log.warning(f"LLM output truncated ({exc}); not retrying")
                break
            except ValueError:
                bad_outputs += 1
                if bad_outputs > 1:
                    break
            except openai.BadRequestError as exc:
                msg = str(exc).lower()
                if self._structured_ok and ("json_schema" in msg or "text.format" in msg or "response_format" in msg):
                    log.warning("structured output not supported by the model; falling back to plain JSON")
                    self._structured_ok = False
                    continue
                if "reasoning" in msg and self.cfg.reasoning_effort:
                    log.warning("reasoning.effort not supported; disabling it")
                    self.cfg.reasoning_effort = None
                    continue
                if "temperature" in msg and self.cfg.temperature is not None:
                    log.warning("temperature not supported; disabling it")
                    self.cfg.temperature = None
                    continue
                log.error(f"LLM bad request: {exc}")
                break
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError) as exc:
                sleep = delay * (2 ** attempt) * (0.5 + random.random())
                log.warning(f"LLM call failed ({type(exc).__name__}); retry {attempt + 1} in {sleep:.1f}s")
                time.sleep(min(sleep, 60))
            except openai.AuthenticationError as exc:
                raise RuntimeError(f"LLM authentication failed: {exc}") from exc
            except openai.APIError as exc:
                log.error(f"LLM call failed ({type(exc).__name__}): {exc}")
                break
        with self.usage.lock:
            self.usage.failures += 1
        return None

    def batch(self, requests: Sequence[LLMRequest]) -> List[Optional[str]]:
        if not requests:
            return []
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            return list(pool.map(self.complete, requests))
