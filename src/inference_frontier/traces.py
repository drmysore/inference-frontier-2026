"""JSONL/CSV trace loader, bursty synthetic trace generator, and replay adapters.

Wraps :func:`inference_frontier.pd_scheduler.simulate_serving` and
:func:`inference_frontier.moe_tiering.simulate_moe_tiering` without modifying
either module, so external or realistic synthetic traces emit identical
:class:`ServingResult` and :class:`TieringResult` dataclasses.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
from typing import Any, Literal

import numpy as np
import torch

from inference_frontier.moe_tiering import (
    PolicyName,
    TierConfig,
    TieringResult,
    generate_uniform_moe_trace,
    generate_zipf_moe_trace,
    simulate_moe_tiering,
)
from inference_frontier.pd_scheduler import (
    Request,
    ServingMode,
    ServingResult,
    generate_agent_workload,
    simulate_serving,
)

TraceFormat = Literal["auto", "jsonl", "csv"]
ArrivalProcess = Literal["poisson", "mmbp"]

_REQUIRED_FIELDS: tuple[str, ...] = (
    "timestamp_ms",
    "session_id",
    "prefix_hash",
    "prompt_tokens",
    "output_tokens",
)
_CSV_FIELDNAMES: tuple[str, ...] = (*_REQUIRED_FIELDS, "expert_ids")
_MASK64 = (1 << 64) - 1


def _stable_seed(*parts: object) -> int:
    digest = hashlib.blake2b("::".join(str(p) for p in parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _gen_token_ids(seed: int, count: int, vocab_offset: int = 0) -> list[int]:
    """Deterministic SplitMix64 token-id sequence matching prefix-cache semantics."""
    out = [0] * count
    state = seed & _MASK64
    for i in range(count):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        z = z ^ (z >> 31)
        out[i] = vocab_offset + (z & 0x3FFF_FFFF)
    return out


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant {token!r} is not allowed")


def _validate_int(value: Any, name: str, ctx: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{ctx}: {name} must be an integer, got {value!r}")
    if value < min_value:
        raise ValueError(f"{ctx}: {name} must be >= {min_value}, got {value}")
    return value


def _validate_float(value: Any, name: str, ctx: str, *, min_value: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{ctx}: {name} must be a number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{ctx}: {name} must be finite, got {value!r}")
    if fval < min_value:
        raise ValueError(f"{ctx}: {name} must be >= {min_value}, got {fval}")
    return fval


def _validate_str(value: Any, name: str, ctx: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{ctx}: {name} must be a string, got {value!r}")
    if not allow_empty and value == "":
        raise ValueError(f"{ctx}: {name} must be non-empty")
    return value


def _validate_expert_ids(value: Any, ctx: str) -> list[list[int]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{ctx}: expert_ids must be a list of list[int] or None, got {type(value).__name__}")
    out: list[list[int]] = []
    for step_idx, step in enumerate(value):
        if not isinstance(step, list):
            raise ValueError(
                f"{ctx}: expert_ids[{step_idx}] must be a list of ints, got {type(step).__name__}"
            )
        parsed_step = [
            _validate_int(eid, f"expert_ids[{step_idx}][{pos}]", ctx, min_value=0)
            for pos, eid in enumerate(step)
        ]
        out.append(parsed_step)
    return out


def _resolve_format(path: Path, fmt: TraceFormat) -> Literal["jsonl", "csv"]:
    if fmt == "jsonl":
        return "jsonl"
    if fmt == "csv":
        return "csv"
    if fmt != "auto":
        raise ValueError(f"Unsupported trace format {fmt!r}; expected 'auto', 'jsonl', or 'csv'")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    raise ValueError(f"Cannot infer trace format from suffix {path.suffix!r}; use .jsonl, .csv, or pass fmt=")


@dataclass(frozen=True)
class TraceRecord:
    """Single prompt/decode trace entry with optional per-token MoE router IDs."""

    timestamp_ms: float
    session_id: str
    prefix_hash: str
    prompt_tokens: int
    output_tokens: int
    expert_ids: list[list[int]] | None = None

    def __post_init__(self) -> None:
        ctx = "TraceRecord"
        ts = _validate_float(self.timestamp_ms, "timestamp_ms", ctx, min_value=0.0)
        object.__setattr__(self, "timestamp_ms", ts)
        _validate_str(self.session_id, "session_id", ctx, allow_empty=False)
        _validate_str(self.prefix_hash, "prefix_hash", ctx, allow_empty=True)
        _validate_int(self.prompt_tokens, "prompt_tokens", ctx, min_value=1)
        _validate_int(self.output_tokens, "output_tokens", ctx, min_value=1)
        validated_experts = _validate_expert_ids(self.expert_ids, ctx)
        object.__setattr__(self, "expert_ids", validated_experts)


def _record_from_mapping(raw: dict[str, Any], ctx: str) -> TraceRecord:
    missing = [k for k in _REQUIRED_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"{ctx}: missing required field(s): {', '.join(missing)}")
    return TraceRecord(
        timestamp_ms=_validate_float(raw["timestamp_ms"], "timestamp_ms", ctx, min_value=0.0),
        session_id=_validate_str(raw["session_id"], "session_id", ctx, allow_empty=False),
        prefix_hash=_validate_str(raw["prefix_hash"], "prefix_hash", ctx, allow_empty=True),
        prompt_tokens=_validate_int(raw["prompt_tokens"], "prompt_tokens", ctx, min_value=1),
        output_tokens=_validate_int(raw["output_tokens"], "output_tokens", ctx, min_value=1),
        expert_ids=_validate_expert_ids(raw.get("expert_ids"), ctx),
    )


def _parse_csv_int(raw: str | None, name: str, ctx: str, *, min_value: int) -> int:
    if raw is None or raw.strip() == "":
        raise ValueError(f"{ctx}: {name} is missing or empty")
    text = raw.strip()
    try:
        value = int(text, 10)
    except ValueError as exc:
        raise ValueError(f"{ctx}: {name} must be an integer, got {raw!r}") from exc
    if value < min_value:
        raise ValueError(f"{ctx}: {name} must be >= {min_value}, got {value}")
    return value


def _parse_csv_float(raw: str | None, name: str, ctx: str, *, min_value: float) -> float:
    if raw is None or raw.strip() == "":
        raise ValueError(f"{ctx}: {name} is missing or empty")
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{ctx}: {name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or value < min_value:
        raise ValueError(f"{ctx}: {name} must be finite and >= {min_value}, got {raw!r}")
    return value


def load_trace(path: str | Path, *, fmt: TraceFormat = "auto") -> list[TraceRecord]:
    """Load and validate trace records from a JSONL or CSV file."""
    trace_path = Path(path)
    resolved = _resolve_format(trace_path, fmt)
    records: list[TraceRecord] = []

    if resolved == "jsonl":
        with trace_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                ctx = f"{trace_path}:{line_no}"
                try:
                    obj = json.loads(stripped, parse_constant=_reject_json_constant)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{ctx}: malformed JSON ({exc})") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"{ctx}: expected JSON object, got {type(obj).__name__}")
                records.append(_record_from_mapping(obj, ctx))
        return records

    with trace_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, restkey="__extra__", restval=None)
        if reader.fieldnames is None:
            raise ValueError(f"{trace_path}: CSV file is empty or missing header row")
        header_set = set(reader.fieldnames)
        missing_cols = [c for c in _REQUIRED_FIELDS if c not in header_set]
        if missing_cols:
            raise ValueError(f"{trace_path}: missing required CSV column(s): {', '.join(missing_cols)}")

        for row_no, row in enumerate(reader, start=2):
            ctx = f"{trace_path}:{row_no}"
            if "__extra__" in row:
                raise ValueError(f"{ctx}: unexpected extra CSV column(s): {row['__extra__']!r}")
            raw_session = row["session_id"]
            raw_prefix = row["prefix_hash"]
            if raw_session is None or raw_session == "":
                raise ValueError(f"{ctx}: session_id must be non-empty")
            if raw_prefix is None:
                raise ValueError(f"{ctx}: prefix_hash column is missing value")

            raw_experts = row.get("expert_ids")
            expert_ids: list[list[int]] | None = None
            if raw_experts is not None and raw_experts.strip() != "":
                try:
                    parsed = json.loads(raw_experts, parse_constant=_reject_json_constant)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{ctx}: malformed expert_ids JSON ({exc})") from exc
                expert_ids = _validate_expert_ids(parsed, ctx)

            records.append(
                TraceRecord(
                    timestamp_ms=_parse_csv_float(row["timestamp_ms"], "timestamp_ms", ctx, min_value=0.0),
                    session_id=raw_session,
                    prefix_hash=raw_prefix,
                    prompt_tokens=_parse_csv_int(row["prompt_tokens"], "prompt_tokens", ctx, min_value=1),
                    output_tokens=_parse_csv_int(row["output_tokens"], "output_tokens", ctx, min_value=1),
                    expert_ids=expert_ids,
                )
            )
    return records


def save_trace(records: Sequence[TraceRecord], path: str | Path, *, fmt: TraceFormat = "auto") -> Path:
    """Serialize validated :class:`TraceRecord` items to JSONL or CSV."""
    trace_path = Path(path)
    resolved = _resolve_format(trace_path, fmt)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(records):
        if not isinstance(rec, TraceRecord):
            raise TypeError(f"records[{idx}] must be a TraceRecord, got {type(rec).__name__}")

    if resolved == "jsonl":
        with trace_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                payload = {
                    "timestamp_ms": rec.timestamp_ms,
                    "session_id": rec.session_id,
                    "prefix_hash": rec.prefix_hash,
                    "prompt_tokens": rec.prompt_tokens,
                    "output_tokens": rec.output_tokens,
                    "expert_ids": rec.expert_ids,
                }
                fh.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
        return trace_path

    with trace_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "timestamp_ms": repr(rec.timestamp_ms),
                    "session_id": rec.session_id,
                    "prefix_hash": rec.prefix_hash,
                    "prompt_tokens": rec.prompt_tokens,
                    "output_tokens": rec.output_tokens,
                    "expert_ids": ""
                    if rec.expert_ids is None
                    else json.dumps(rec.expert_ids, separators=(",", ":"), allow_nan=False),
                }
            )
    return trace_path


def generate_bursty_trace(
    num_requests: int = 128,
    *,
    num_tenants: int = 16,
    num_shared_prefixes: int = 4,
    shared_prefix_prob: float = 0.8,
    arrival_process: ArrivalProcess = "mmbp",
    mean_arrival_rate_rps: float = 16.0,
    burst_rate_multiplier: float = 6.0,
    burst_mean_stay_reqs: float = 16.0,
    idle_mean_stay_reqs: float = 8.0,
    prompt_log_mean: float = 7.2,
    prompt_log_sigma: float = 0.65,
    output_log_mean: float = 4.4,
    output_log_sigma: float = 0.95,
    min_prompt_tokens: int = 64,
    max_prompt_tokens: int = 8192,
    min_output_tokens: int = 8,
    max_output_tokens: int = 1024,
    include_expert_ids: bool = True,
    num_experts: int = 384,
    active_k: int = 6,
    expert_alpha: float = 1.25,
    num_expert_regimes: int = 4,
    regime_stay_prob: float = 0.985,
    expert_tokens_per_request: int | None = None,
    seed: int = 0,
) -> list[TraceRecord]:
    """Generate a realistic synthetic trace with bursty arrivals and temporal MoE routing.

    Models four properties absent from uniform benchmarks:
    1. Arrivals: homogeneous Poisson or 2-state Markov-modulated bursty (MMBP)
       inter-arrivals calibrated to ``mean_arrival_rate_rps``.
    2. Lengths: clipped lognormal (heavy-tailed) prompt and output lengths.
    3. Cross-tenant prefixes: multiple tenants share Zipf-weighted system prompt
       ``prefix_hash`` identifiers with probability ``shared_prefix_prob``.
    4. MoE routing: Markov-switching hot-expert regimes with Zipf sampling
       without replacement inside each regime.
    """
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")
    if num_tenants <= 0:
        raise ValueError("num_tenants must be positive")
    if num_shared_prefixes < 0:
        raise ValueError("num_shared_prefixes must be non-negative")
    if not (0.0 <= shared_prefix_prob <= 1.0):
        raise ValueError("shared_prefix_prob must be in [0, 1]")
    if shared_prefix_prob > 0.0 and num_shared_prefixes == 0:
        raise ValueError("num_shared_prefixes must be positive when shared_prefix_prob > 0")
    if arrival_process not in ("poisson", "mmbp"):
        raise ValueError(f"Unsupported arrival_process {arrival_process!r}; expected 'poisson' or 'mmbp'")
    if mean_arrival_rate_rps <= 0.0:
        raise ValueError("mean_arrival_rate_rps must be positive")
    if burst_rate_multiplier < 1.0:
        raise ValueError("burst_rate_multiplier must be >= 1.0")
    if burst_mean_stay_reqs <= 0.0 or idle_mean_stay_reqs <= 0.0:
        raise ValueError("MMBP stay lengths must be positive")
    if prompt_log_sigma < 0.0 or output_log_sigma < 0.0:
        raise ValueError("lognormal sigma must be non-negative")
    if not (1 <= min_prompt_tokens <= max_prompt_tokens):
        raise ValueError("invalid min_prompt_tokens / max_prompt_tokens")
    if not (1 <= min_output_tokens <= max_output_tokens):
        raise ValueError("invalid min_output_tokens / max_output_tokens")
    if include_expert_ids:
        if num_experts <= 0 or not (1 <= active_k <= num_experts):
            raise ValueError("invalid num_experts / active_k")
        if expert_alpha < 0.0:
            raise ValueError("expert_alpha must be non-negative")
        if num_expert_regimes <= 0:
            raise ValueError("num_expert_regimes must be positive")
        if not (0.0 <= regime_stay_prob <= 1.0):
            raise ValueError("regime_stay_prob must be in [0, 1]")
        if expert_tokens_per_request is not None and expert_tokens_per_request <= 0:
            raise ValueError("expert_tokens_per_request must be positive when provided")

    if num_requests == 0:
        return []

    rng = np.random.default_rng(seed)

    # Zipf-weighted shared system prompt hashes across tenants.
    shared_hashes = [
        f"sys-{hashlib.blake2b(f'{seed}:{i}'.encode('utf-8'), digest_size=6).hexdigest()}"
        for i in range(num_shared_prefixes)
    ]
    if num_shared_prefixes > 0:
        p_weights = np.arange(1, num_shared_prefixes + 1, dtype=np.float64) ** (-0.9)
        shared_prefix_dist = p_weights / p_weights.sum()
    else:
        shared_prefix_dist = np.array([], dtype=np.float64)

    # Calibrate 2-state MMBP so stationary mean inter-arrival equals 1000 / mean_arrival_rate_rps.
    p_burst_to_idle = min(1.0, 1.0 / burst_mean_stay_reqs)
    p_idle_to_burst = min(1.0, 1.0 / idle_mean_stay_reqs)
    pi_burst = p_idle_to_burst / (p_idle_to_burst + p_burst_to_idle)
    pi_idle = 1.0 - pi_burst
    mean_rate_per_ms = mean_arrival_rate_rps / 1000.0
    low_rate_per_ms = mean_rate_per_ms * (pi_idle + pi_burst / burst_rate_multiplier)
    high_rate_per_ms = burst_rate_multiplier * low_rate_per_ms
    in_burst = bool(rng.random() < pi_burst)

    # Precompute Zipf probabilities and per-regime expert permutations.
    if include_expert_ids:
        ranks = np.arange(1, num_experts + 1, dtype=np.float64)
        e_weights = ranks ** (-expert_alpha)
        expert_probs = e_weights / e_weights.sum()
        regime_orders = [rng.permutation(num_experts) for _ in range(num_expert_regimes)]
        cur_regime = int(rng.integers(0, num_expert_regimes))
    else:
        expert_probs = np.array([], dtype=np.float64)
        regime_orders = []
        cur_regime = 0

    records: list[TraceRecord] = []
    t_ms = 0.0
    for req_id in range(num_requests):
        if req_id > 0:
            if arrival_process == "poisson":
                t_ms += float(rng.exponential(1.0 / mean_rate_per_ms))
            else:
                if in_burst and rng.random() < p_burst_to_idle:
                    in_burst = False
                elif not in_burst and rng.random() < p_idle_to_burst:
                    in_burst = True
                rate = high_rate_per_ms if in_burst else low_rate_per_ms
                t_ms += float(rng.exponential(1.0 / rate))

        tenant_id = int(rng.integers(0, num_tenants))
        session_id = f"tenant-{tenant_id:03d}"

        if num_shared_prefixes > 0 and rng.random() < shared_prefix_prob:
            prefix_idx = int(rng.choice(num_shared_prefixes, p=shared_prefix_dist))
            prefix_hash = shared_hashes[prefix_idx]
        else:
            prefix_hash = f"uniq-{seed}-{req_id:06d}"

        prompt_tokens = int(
            np.clip(round(float(rng.lognormal(prompt_log_mean, prompt_log_sigma))), min_prompt_tokens, max_prompt_tokens)
        )
        output_tokens = int(
            np.clip(round(float(rng.lognormal(output_log_mean, output_log_sigma))), min_output_tokens, max_output_tokens)
        )

        expert_ids: list[list[int]] | None = None
        if include_expert_ids:
            n_steps = output_tokens if expert_tokens_per_request is None else expert_tokens_per_request
            expert_ids = []
            for _ in range(n_steps):
                if num_expert_regimes > 1 and rng.random() > regime_stay_prob:
                    # Transition to a different regime to create distinct expert bursts.
                    offset = int(rng.integers(1, num_expert_regimes))
                    cur_regime = (cur_regime + offset) % num_expert_regimes
                chosen_ranks = rng.choice(num_experts, size=active_k, replace=False, p=expert_probs)
                order = regime_orders[cur_regime]
                expert_ids.append([int(order[r]) for r in chosen_ranks])

        records.append(
            TraceRecord(
                timestamp_ms=t_ms,
                session_id=session_id,
                prefix_hash=prefix_hash,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                expert_ids=expert_ids,
            )
        )
    return records


def replay_pd_serving(
    records: Sequence[TraceRecord],
    mode: ServingMode = "disagg_kv_aware",
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    *,
    shared_prefix_tokens: int | None = None,
    max_cache_tokens: int = 16384,
    prefill_tokens_per_ms: float = 32.0,
    prefill_chunk_tokens: int = 512,
    decode_step_ms: float = 12.0,
    decode_batch_slope_ms: float = 0.6,
    decode_max_batch: int = 64,
    kv_bytes_per_token_mb: float = 0.08,
    rdma_bw_gbps: float = 50.0,
    rdma_base_latency_ms: float = 0.15,
    shared_prefix_ratio: float = 0.75,
) -> ServingResult:
    """Replay trace records through :func:`pd_scheduler.simulate_serving`."""
    if shared_prefix_tokens is not None and shared_prefix_tokens < 0:
        raise ValueError("shared_prefix_tokens must be non-negative when provided")

    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    requests: list[Request] = []
    for req_id, rec in enumerate(ordered):
        if not isinstance(rec, TraceRecord):
            raise TypeError(f"records[{req_id}] must be a TraceRecord, got {type(rec).__name__}")
        prefix_id: str | None = rec.prefix_hash if rec.prefix_hash != "" else None
        token_ids: tuple[int, ...] | None = None
        if shared_prefix_tokens is not None and prefix_id is not None and shared_prefix_tokens > 0:
            shared_len = min(rec.prompt_tokens, shared_prefix_tokens)
            suffix_len = rec.prompt_tokens - shared_len
            prefix = _gen_token_ids(_stable_seed("prefix", prefix_id), shared_len, vocab_offset=1_000_000)
            suffix = _gen_token_ids(
                _stable_seed("suffix", rec.session_id, req_id), suffix_len, vocab_offset=100
            )
            token_ids = tuple(prefix + suffix)

        requests.append(
            Request(
                req_id=req_id,
                arrival_ms=rec.timestamp_ms,
                prompt_tokens=rec.prompt_tokens,
                output_tokens=rec.output_tokens,
                shared_prefix_id=prefix_id,
                token_ids=token_ids,
            )
        )

    return simulate_serving(
        requests,
        mode=mode,
        num_prefill_workers=num_prefill_workers,
        num_decode_workers=num_decode_workers,
        max_cache_tokens=max_cache_tokens,
        prefill_tokens_per_ms=prefill_tokens_per_ms,
        prefill_chunk_tokens=prefill_chunk_tokens,
        decode_step_ms=decode_step_ms,
        decode_batch_slope_ms=decode_batch_slope_ms,
        decode_max_batch=decode_max_batch,
        kv_bytes_per_token_mb=kv_bytes_per_token_mb,
        rdma_bw_gbps=rdma_bw_gbps,
        rdma_base_latency_ms=rdma_base_latency_ms,
        shared_prefix_ratio=shared_prefix_ratio,
    )


def replay_moe_tiering(
    records: Sequence[TraceRecord],
    config: TierConfig | None = None,
    policy: PolicyName = "lru",
) -> TieringResult:
    """Replay per-token ``expert_ids`` from trace records through :func:`simulate_moe_tiering`."""
    if not records:
        return simulate_moe_tiering([], config=config, policy=policy)

    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    flat_trace: list[list[int]] = []
    missing_indices: list[int] = []
    for idx, rec in enumerate(ordered):
        if not isinstance(rec, TraceRecord):
            raise TypeError(f"records[{idx}] must be a TraceRecord, got {type(rec).__name__}")
        if rec.expert_ids is None:
            missing_indices.append(idx)
            continue
        flat_trace.extend(rec.expert_ids)

    if missing_indices:
        first = missing_indices[0]
        raise ValueError(
            f"{len(missing_indices)} trace record(s) missing expert_ids required for MoE tiering replay "
            f"(first missing index: {first})"
        )

    return simulate_moe_tiering(flat_trace, config=config, policy=policy)


def summarize_trace(records: Sequence[TraceRecord]) -> dict[str, float | int]:
    """Compute descriptive arrival, length, prefix-sharing, and MoE step statistics."""
    if not records:
        return {
            "num_requests": 0,
            "unique_sessions": 0,
            "unique_prefixes": 0,
            "shared_prefix_req_frac": 0.0,
            "iat_mean_ms": 0.0,
            "iat_cv": 0.0,
            "prompt_p50": 0.0,
            "prompt_p95": 0.0,
            "prompt_max": 0,
            "output_p50": 0.0,
            "output_p95": 0.0,
            "output_max": 0,
            "total_expert_steps": 0,
        }

    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    timestamps = np.asarray([r.timestamp_ms for r in ordered], dtype=np.float64)
    iats = np.diff(timestamps) if len(timestamps) > 1 else np.array([], dtype=np.float64)
    iat_mean = float(np.mean(iats)) if iats.size > 0 else 0.0
    iat_cv = float(np.std(iats) / iat_mean) if iats.size > 0 and iat_mean > 0.0 else 0.0

    prompts = np.asarray([r.prompt_tokens for r in ordered], dtype=np.float64)
    outputs = np.asarray([r.output_tokens for r in ordered], dtype=np.float64)
    prefix_counts: dict[str, int] = {}
    for r in ordered:
        if r.prefix_hash != "":
            prefix_counts[r.prefix_hash] = prefix_counts.get(r.prefix_hash, 0) + 1
    shared_reqs = sum(1 for r in ordered if r.prefix_hash != "" and prefix_counts[r.prefix_hash] > 1)
    total_expert_steps = sum(len(r.expert_ids) for r in ordered if r.expert_ids is not None)

    return {
        "num_requests": len(ordered),
        "unique_sessions": len({r.session_id for r in ordered}),
        "unique_prefixes": len(prefix_counts),
        "shared_prefix_req_frac": shared_reqs / len(ordered),
        "iat_mean_ms": iat_mean,
        "iat_cv": iat_cv,
        "prompt_p50": float(np.percentile(prompts, 50)),
        "prompt_p95": float(np.percentile(prompts, 95)),
        "prompt_max": int(np.max(prompts)),
        "output_p50": float(np.percentile(outputs, 50)),
        "output_p95": float(np.percentile(outputs, 95)),
        "output_max": int(np.max(outputs)),
        "total_expert_steps": total_expert_steps,
    }


def _agent_workload_to_trace(requests: Sequence[Request]) -> list[TraceRecord]:
    return [
        TraceRecord(
            timestamp_ms=r.arrival_ms,
            session_id=f"session-{r.shared_prefix_id}" if r.shared_prefix_id is not None else f"req-{r.req_id}",
            prefix_hash=f"session-{r.shared_prefix_id}" if r.shared_prefix_id is not None else "",
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
            expert_ids=None,
        )
        for r in requests
    ]


def _moe_steps_to_trace(expert_trace: list[list[int]], *, chunk_steps: int = 16) -> list[TraceRecord]:
    records: list[TraceRecord] = []
    for idx in range(0, len(expert_trace), chunk_steps):
        chunk = expert_trace[idx : idx + chunk_steps]
        records.append(
            TraceRecord(
                timestamp_ms=float(idx),
                session_id="moe-replay",
                prefix_hash="",
                prompt_tokens=64,
                output_tokens=len(chunk),
                expert_ids=chunk,
            )
        )
    return records


def run_benchmark() -> str:
    """Compare uniform synthetic vs. bursty trace replay across P/D serving and MoE tiering.

    All outputs are analytical simulation, not hardware measurement.
    """
    torch.set_num_threads(1)

    num_pd_requests = 128
    uniform_agent_reqs = generate_agent_workload(
        num_requests=num_pd_requests,
        num_sessions=8,
        arrival_rate_rps=16.0,
        base_prompt_tokens=1536,
        turn_growth_tokens=192,
        output_tokens=64,
        seed=0,
    )
    uniform_pd_trace = _agent_workload_to_trace(uniform_agent_reqs)
    bursty_pd_trace = generate_bursty_trace(
        num_requests=num_pd_requests,
        num_tenants=16,
        num_shared_prefixes=4,
        shared_prefix_prob=0.8,
        arrival_process="mmbp",
        mean_arrival_rate_rps=16.0,
        burst_rate_multiplier=6.0,
        burst_mean_stay_reqs=16.0,
        idle_mean_stay_reqs=8.0,
        include_expert_ids=False,
        seed=0,
    )

    u_pd_stats = summarize_trace(uniform_pd_trace)
    b_pd_stats = summarize_trace(bursty_pd_trace)

    pd_rows: list[tuple[str, ServingResult]] = []
    for label, trace in (
        ("Uniform Synthetic (8-sess agent)", uniform_pd_trace),
        ("Bursty MMBP (16-tenant, 4 sys)", bursty_pd_trace),
    ):
        for mode in ("colocated_rr", "disagg_kv_aware"):
            res = replay_pd_serving(
                trace,
                mode=mode,
                num_prefill_workers=2,
                num_decode_workers=2,
                shared_prefix_tokens=512 if "Bursty" in label else None,
            )
            pd_rows.append((f"{label} · `{mode}`", res))

    # MoE tiering replay: equal 800-token budgets across uniform, stationary Zipf, and Markov bursty.
    moe_cfg = TierConfig()
    moe_tokens = 800
    uniform_moe_trace = _moe_steps_to_trace(
        generate_uniform_moe_trace(
            num_tokens=moe_tokens,
            num_experts=moe_cfg.num_experts,
            active_k=moe_cfg.active_k,
            seed=0,
        )
    )
    zipf_moe_trace = _moe_steps_to_trace(
        generate_zipf_moe_trace(
            num_tokens=moe_tokens,
            num_experts=moe_cfg.num_experts,
            active_k=moe_cfg.active_k,
            alpha=1.25,
            seed=0,
        )
    )
    bursty_moe_trace = generate_bursty_trace(
        num_requests=50,
        include_expert_ids=True,
        num_experts=moe_cfg.num_experts,
        active_k=moe_cfg.active_k,
        expert_alpha=1.25,
        num_expert_regimes=4,
        regime_stay_prob=0.985,
        expert_tokens_per_request=16,
        seed=0,
    )

    moe_rows: list[tuple[str, TieringResult]] = []
    for label, trace in (
        ("Uniform Random", uniform_moe_trace),
        ("Stationary Zipf (`α=1.25`)", zipf_moe_trace),
        ("Bursty Markov (4 regimes, `p_stay=0.985`)", bursty_moe_trace),
    ):
        for policy in ("lru", "lfu", "frequency_prefetch"):
            res = replay_moe_tiering(trace, config=moe_cfg, policy=policy)
            moe_rows.append((f"{label} · `{policy}`", res))

    pd_table = "\n".join(
        f"| {label} | {r.prefix_hit_rate * 100:.1f}% | {r.ttft_p50_ms:.2f} | {r.ttft_p99_ms:.2f} | "
        f"{r.tpot_p50_ms:.2f} | {r.tpot_p99_ms:.2f} | {r.throughput_tok_s:.1f} | {r.mean_kv_transfer_ms:.2f} |"
        for label, r in pd_rows
    )
    moe_table = "\n".join(
        f"| {label} | {r.gpu_hit_rate * 100:.1f}% | {r.fast_tier_hit_rate * 100:.1f}% | "
        f"{r.nvme_miss_rate * 100:.1f}% | {r.mean_step_latency_ms:.2f} | {r.p95_step_latency_ms:.2f} | "
        f"{r.tokens_per_sec:.2f} | {r.prefetch_hits}/{r.prefetch_issued} |"
        for label, r in moe_rows
    )

    return "\n".join(
        [
            "### Trace Replay Benchmark (analytical simulation, not hardware measurement)",
            "",
            f"Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
            f"`PyTorch {torch.__version__}`, `NumPy {np.__version__}`, CPU-only, 1 thread.",
            "",
            "#### Workload Summary",
            "",
            "| Workload | Requests | Sessions | Unique Prefixes | Shared Req % | IAT Mean (ms) | IAT CV | Prompt p50 / p95 / max | Output p50 / p95 / max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| Uniform Synthetic (8-sess agent) | {u_pd_stats['num_requests']} | {u_pd_stats['unique_sessions']} | "
            f"{u_pd_stats['unique_prefixes']} | {u_pd_stats['shared_prefix_req_frac'] * 100:.1f}% | "
            f"{u_pd_stats['iat_mean_ms']:.2f} | {u_pd_stats['iat_cv']:.2f} | "
            f"{u_pd_stats['prompt_p50']:.0f} / {u_pd_stats['prompt_p95']:.0f} / {u_pd_stats['prompt_max']} | "
            f"{u_pd_stats['output_p50']:.0f} / {u_pd_stats['output_p95']:.0f} / {u_pd_stats['output_max']} |",
            f"| Bursty MMBP (16-tenant, 4 sys) | {b_pd_stats['num_requests']} | {b_pd_stats['unique_sessions']} | "
            f"{b_pd_stats['unique_prefixes']} | {b_pd_stats['shared_prefix_req_frac'] * 100:.1f}% | "
            f"{b_pd_stats['iat_mean_ms']:.2f} | {b_pd_stats['iat_cv']:.2f} | "
            f"{b_pd_stats['prompt_p50']:.0f} / {b_pd_stats['prompt_p95']:.0f} / {b_pd_stats['prompt_max']} | "
            f"{b_pd_stats['output_p50']:.0f} / {b_pd_stats['output_p95']:.0f} / {b_pd_stats['output_max']} |",
            "",
            "#### P/D Serving Replay (`2P + 2D` vs. `4` Colocated, `max_cache_tokens=16384`)",
            "",
            "> Bursty trace replays with fixed `shared_prefix_tokens=512` for cross-tenant system prompts; "
            "uniform agent trace replays with default `shared_prefix_ratio=0.75`.",
            "",
            "| Workload · Mode | Prefix Hit | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Throughput (tok/s) | Mean KV Xfer (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            pd_table,
            "",
            f"#### MoE 3-Tier Offloading Replay (`{moe_cfg.num_experts}` experts, top-{moe_cfg.active_k}, "
            f"`{moe_cfg.expert_size_mb:.0f}` MB/expert, `{moe_cfg.gpu_slots}` GPU / `{moe_cfg.ram_slots}` RAM, "
            f"`{moe_tokens}` tokens)",
            "",
            "| Workload · Policy | GPU Hit | Fast-Tier (GPU+RAM) | NVMe Miss | Mean Step (ms) | p95 Step (ms) | Effective tok/s | Prefetch Hits/Issued |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            moe_table,
        ]
    )


if __name__ == "__main__":
    print(run_benchmark())
