"""Strict importers for Mooncake FAST'25 JSONL and Azure LLM Inference CSV traces.

Converts external public trace schemas into canonical :class:`TraceRecord` lists
compatible with :func:`inference_frontier.traces.replay_pd_serving`, and provides
schema-faithful **synthetic** fixture generators for testing and analytical
simulation (never real downloaded production traces).
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import platform
import tempfile
from typing import Any, Literal

import numpy as np
import torch

from inference_frontier.pd_scheduler import Request, ServingMode, ServingResult, simulate_serving
from inference_frontier.traces import (
    TraceRecord,
    _gen_token_ids,
    _parse_csv_int,
    _reject_json_constant,
    _stable_seed,
    _validate_float,
    _validate_int,
    _validate_str,
    load_trace,
    replay_pd_serving,
    summarize_trace,
)

MOONCAKE_BLOCK_SIZE = 512
_MOONCAKE_PREFIX_TAG = "mc:"

DetectedTraceFormat = Literal["mooncake_jsonl", "azure_csv", "canonical_jsonl", "canonical_csv"]
ImportTraceFormat = Literal["auto", "mooncake_jsonl", "azure_csv", "canonical_jsonl", "canonical_csv"]
MooncakePrefixMode = Literal["full", "leading"]
ZeroTokenPolicy = Literal["error", "skip"]
MooncakeWorkload = Literal["toolagent", "conversation"]
AzureWorkload = Literal["code", "conversation"]

MOONCAKE_REQUIRED_FIELDS: tuple[str, ...] = ("timestamp", "input_length", "output_length", "hash_ids")
CANONICAL_REQUIRED_FIELDS: tuple[str, ...] = (
    "timestamp_ms",
    "session_id",
    "prefix_hash",
    "prompt_tokens",
    "output_tokens",
)
AZURE_REQUIRED_COLUMNS: tuple[str, ...] = ("TIMESTAMP", "ContextTokens", "GeneratedTokens")
AZURE_SESSION_COLUMNS: tuple[str, ...] = ("SessionId", "session_id", "ConversationId", "conversation_id")
AZURE_PREFIX_COLUMNS: tuple[str, ...] = ("PrefixHash", "prefix_hash", "SharedPrefixId", "shared_prefix_id")

_MOONCAKE_REQUIRED_SET = frozenset(MOONCAKE_REQUIRED_FIELDS)
_CANONICAL_REQUIRED_SET = frozenset(CANONICAL_REQUIRED_FIELDS)
_AZURE_REQUIRED_SET = frozenset(AZURE_REQUIRED_COLUMNS)


def _validate_zero_token_policy(policy: ZeroTokenPolicy) -> None:
    if policy not in ("error", "skip"):
        raise ValueError(f"Unsupported zero_token_policy {policy!r}; expected 'error' or 'skip'")


def _validate_mooncake_options(prefix_mode: MooncakePrefixMode, prefix_blocks: int, block_size: int) -> None:
    if prefix_mode not in ("full", "leading"):
        raise ValueError(f"Unsupported prefix_mode {prefix_mode!r}; expected 'full' or 'leading'")
    if isinstance(prefix_blocks, bool) or not isinstance(prefix_blocks, int) or prefix_blocks < 1:
        raise ValueError(f"prefix_blocks must be an integer >= 1, got {prefix_blocks!r}")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be an integer >= 1, got {block_size!r}")


def _sample_mmbp_timestamps_ms(
    rng: np.random.Generator,
    num_requests: int,
    *,
    mean_arrival_rate_rps: float,
    burst_rate_multiplier: float,
    burst_mean_stay_reqs: float,
    idle_mean_stay_reqs: float,
) -> list[float]:
    if mean_arrival_rate_rps <= 0.0:
        raise ValueError("mean_arrival_rate_rps must be positive")
    if burst_rate_multiplier < 1.0:
        raise ValueError("burst_rate_multiplier must be >= 1.0")
    if burst_mean_stay_reqs <= 0.0 or idle_mean_stay_reqs <= 0.0:
        raise ValueError("MMBP stay lengths must be positive")
    if num_requests == 0:
        return []

    p_burst_to_idle = min(1.0, 1.0 / burst_mean_stay_reqs)
    p_idle_to_burst = min(1.0, 1.0 / idle_mean_stay_reqs)
    pi_burst = p_idle_to_burst / (p_idle_to_burst + p_burst_to_idle)
    pi_idle = 1.0 - pi_burst
    mean_rate_per_ms = mean_arrival_rate_rps / 1000.0
    low_rate_per_ms = mean_rate_per_ms * (pi_idle + pi_burst / burst_rate_multiplier)
    high_rate_per_ms = burst_rate_multiplier * low_rate_per_ms
    in_burst = bool(rng.random() < pi_burst)

    timestamps = [0.0] * num_requests
    t_ms = 0.0
    for i in range(1, num_requests):
        if in_burst and rng.random() < p_burst_to_idle:
            in_burst = False
        elif not in_burst and rng.random() < p_idle_to_burst:
            in_burst = True
        rate = high_rate_per_ms if in_burst else low_rate_per_ms
        t_ms += float(rng.exponential(1.0 / rate))
        timestamps[i] = t_ms
    return timestamps


def encode_mooncake_prefix_hash(hash_ids: Sequence[int]) -> str:
    """Encode Mooncake FAST'25 block ``hash_ids`` losslessly into ``TraceRecord.prefix_hash``."""
    if not hash_ids:
        return ""
    parts: list[str] = []
    for idx, h in enumerate(hash_ids):
        _validate_int(h, f"hash_ids[{idx}]", "encode_mooncake_prefix_hash", min_value=0)
        parts.append(str(h))
    return _MOONCAKE_PREFIX_TAG + ",".join(parts)


def decode_mooncake_prefix_hash(prefix_hash: str) -> tuple[int, ...]:
    """Decode an ``mc:``-tagged ``TraceRecord.prefix_hash`` back into block hash IDs."""
    if not isinstance(prefix_hash, str):
        raise ValueError(f"prefix_hash must be a string, got {type(prefix_hash).__name__}")
    if prefix_hash == "":
        return ()
    if not prefix_hash.startswith(_MOONCAKE_PREFIX_TAG):
        raise ValueError(
            f"prefix_hash {prefix_hash!r} does not carry Mooncake prefix tag {_MOONCAKE_PREFIX_TAG!r}"
        )
    body = prefix_hash[len(_MOONCAKE_PREFIX_TAG) :]
    if body == "":
        raise ValueError(f"malformed Mooncake prefix_hash {prefix_hash!r}: empty block list")
    out: list[int] = []
    for idx, token in enumerate(body.split(",")):
        if token == "" or not token.isascii() or not token.isdigit():
            raise ValueError(
                f"malformed Mooncake prefix_hash {prefix_hash!r}: invalid block id {token!r} at index {idx}"
            )
        out.append(int(token, 10))
    return tuple(out)


def detect_trace_format(path: str | Path) -> DetectedTraceFormat:
    """Detect trace format strictly from file content (independent of filename suffix).

    Distinguishes ``mooncake_jsonl``, ``canonical_jsonl``, ``azure_csv``, and
    ``canonical_csv`` by inspecting the first non-empty line.
    """
    trace_path = Path(path)
    first_line: str | None = None
    first_line_no = 0
    with trace_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if stripped:
                first_line = stripped
                first_line_no = line_no
                break

    if first_line is None:
        raise ValueError(f"{trace_path}: cannot detect trace format from empty file")

    if first_line.startswith("{") or trace_path.suffix.lower() == ".jsonl":
        ctx = f"{trace_path}:{first_line_no}"
        try:
            obj = json.loads(first_line, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{ctx}: malformed JSON while detecting format ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{ctx}: expected JSON object for JSONL trace, got {type(obj).__name__}")
        keys = set(obj.keys())
        if _MOONCAKE_REQUIRED_SET <= keys:
            return "mooncake_jsonl"
        if _CANONICAL_REQUIRED_SET <= keys:
            return "canonical_jsonl"
        raise ValueError(
            f"{ctx}: unrecognized JSONL schema with keys {sorted(keys)}; expected Mooncake "
            f"{list(MOONCAKE_REQUIRED_FIELDS)} or canonical {list(CANONICAL_REQUIRED_FIELDS)}"
        )

    header = next(csv.reader([first_line]), [])
    header_set = set(header)
    if _AZURE_REQUIRED_SET <= header_set:
        return "azure_csv"
    if _CANONICAL_REQUIRED_SET <= header_set:
        return "canonical_csv"
    raise ValueError(
        f"{trace_path}:{first_line_no}: unrecognized CSV header {header}; expected Azure "
        f"{list(AZURE_REQUIRED_COLUMNS)} or canonical {list(CANONICAL_REQUIRED_FIELDS)}"
    )


def _validate_mooncake_mapping(
    raw: dict[str, Any],
    ctx: str,
    *,
    block_size: int,
    validate_block_count: bool,
) -> tuple[float, int, int, list[int], str | None]:
    missing = [k for k in MOONCAKE_REQUIRED_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"{ctx}: missing required Mooncake field(s): {', '.join(missing)}")

    ts = _validate_float(raw["timestamp"], "timestamp", ctx, min_value=0.0)
    in_len = _validate_int(raw["input_length"], "input_length", ctx, min_value=0)
    out_len = _validate_int(raw["output_length"], "output_length", ctx, min_value=0)

    raw_hashes = raw["hash_ids"]
    if not isinstance(raw_hashes, list):
        raise ValueError(f"{ctx}: hash_ids must be a list of integers, got {type(raw_hashes).__name__}")
    hash_ids = [
        _validate_int(h, f"hash_ids[{idx}]", ctx, min_value=0) for idx, h in enumerate(raw_hashes)
    ]

    if validate_block_count:
        expected_blocks = math.ceil(in_len / block_size) if in_len > 0 else 0
        if len(hash_ids) != expected_blocks:
            raise ValueError(
                f"{ctx}: expected {expected_blocks} block hash(es) for input_length={in_len} and "
                f"block_size={block_size}, got {len(hash_ids)}"
            )

    raw_session = raw.get("session_id")
    session_id: str | None = None
    if raw_session is not None:
        session_id = _validate_str(raw_session, "session_id", ctx, allow_empty=False)

    return ts, in_len, out_len, hash_ids, session_id


def load_mooncake_trace(
    path: str | Path,
    *,
    prefix_mode: MooncakePrefixMode = "full",
    prefix_blocks: int = 1,
    block_size: int = MOONCAKE_BLOCK_SIZE,
    normalize_timestamps: bool = False,
    validate_block_count: bool = False,
    zero_token_policy: ZeroTokenPolicy = "error",
) -> list[TraceRecord]:
    """Load and normalize a Mooncake FAST'25 JSONL trace into canonical :class:`TraceRecord` items.

    Required per-line JSON keys: ``timestamp`` (ms, >= 0), ``input_length``,
    ``output_length``, and ``hash_ids`` (list of non-negative integer 512-token
    prefix block hashes). Blank lines are ignored; malformed lines raise
    ``ValueError`` with file and 1-based line number.
    """
    _validate_zero_token_policy(zero_token_policy)
    _validate_mooncake_options(prefix_mode, prefix_blocks, block_size)

    trace_path = Path(path)
    records: list[TraceRecord] = []
    data_idx = 0

    with trace_path.open("r", encoding="utf-8-sig") as fh:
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

            ts, in_len, out_len, hash_ids, opt_session = _validate_mooncake_mapping(
                obj,
                ctx,
                block_size=block_size,
                validate_block_count=validate_block_count,
            )
            if in_len == 0 or out_len == 0:
                if zero_token_policy == "skip":
                    continue
                zero_field = "input_length" if in_len == 0 else "output_length"
                raise ValueError(
                    f"{ctx}: {zero_field} must be >= 1 for TraceRecord (pass zero_token_policy='skip' to drop)"
                )

            selected = hash_ids if prefix_mode == "full" else hash_ids[:prefix_blocks]
            prefix_hash = encode_mooncake_prefix_hash(selected)
            session_id = opt_session if opt_session is not None else f"mooncake-req-{data_idx:06d}"
            data_idx += 1

            records.append(
                TraceRecord(
                    timestamp_ms=ts,
                    session_id=session_id,
                    prefix_hash=prefix_hash,
                    prompt_tokens=in_len,
                    output_tokens=out_len,
                    expert_ids=None,
                )
            )

    if normalize_timestamps and records:
        min_ts = min(r.timestamp_ms for r in records)
        if min_ts > 0.0:
            records = [
                TraceRecord(
                    timestamp_ms=max(0.0, r.timestamp_ms - min_ts),
                    session_id=r.session_id,
                    prefix_hash=r.prefix_hash,
                    prompt_tokens=r.prompt_tokens,
                    output_tokens=r.output_tokens,
                    expert_ids=r.expert_ids,
                )
                for r in records
            ]
    return records


def _parse_azure_timestamp(raw: str | None, ctx: str) -> tuple[datetime, bool]:
    if raw is None or raw.strip() == "":
        raise ValueError(f"{ctx}: TIMESTAMP is missing or empty")
    text = raw.strip()
    if "T" not in text and "t" not in text and " " not in text:
        raise ValueError(f"{ctx}: TIMESTAMP must include date and time components, got {raw!r}")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{ctx}: malformed ISO-8601 TIMESTAMP {raw!r} ({exc})") from exc
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc), True
    return dt.replace(tzinfo=timezone.utc), False


def _resolve_optional_column(
    header: Sequence[str],
    aliases: Sequence[str],
    label: str,
    path: Path,
) -> str | None:
    present = [col for col in aliases if col in header]
    if len(present) > 1:
        raise ValueError(f"{path}: ambiguous optional {label} columns: {', '.join(present)}")
    return present[0] if present else None


def load_azure_trace(
    path: str | Path,
    *,
    zero_token_policy: ZeroTokenPolicy = "error",
    session_as_prefix: bool = False,
) -> list[TraceRecord]:
    """Load and normalize an Azure LLM Inference CSV trace into canonical :class:`TraceRecord` items.

    Requires ``TIMESTAMP`` (ISO-8601 date-time; Python 3.12 handles 0-9 fractional
    digits, ``Z``, and offsets), ``ContextTokens``, and ``GeneratedTokens``.
    Optionally recognizes one session column (``SessionId`` / ``session_id`` /
    ``ConversationId`` / ``conversation_id``) and one prefix column
    (``PrefixHash`` / ``prefix_hash`` / ``SharedPrefixId`` / ``shared_prefix_id``).
    Timestamps are rebased to ``0.0`` ms at the earliest record; mixing naive and
    timezone-aware timestamps in the same file raises ``ValueError``.
    """
    _validate_zero_token_policy(zero_token_policy)

    trace_path = Path(path)
    pending: list[tuple[datetime, str, str, int, int]] = []
    tz_aware_flag: bool | None = None
    data_idx = 0

    with trace_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, restkey="__extra__", restval=None)
        if reader.fieldnames is None:
            raise ValueError(f"{trace_path}: CSV file is empty or missing header row")
        header = list(reader.fieldnames)
        if len(set(header)) != len(header):
            raise ValueError(f"{trace_path}: duplicate CSV header column(s) in {header}")
        missing_cols = [c for c in AZURE_REQUIRED_COLUMNS if c not in header]
        if missing_cols:
            raise ValueError(f"{trace_path}: missing required Azure CSV column(s): {', '.join(missing_cols)}")

        session_col = _resolve_optional_column(header, AZURE_SESSION_COLUMNS, "session", trace_path)
        prefix_col = _resolve_optional_column(header, AZURE_PREFIX_COLUMNS, "prefix", trace_path)

        for row_no, row in enumerate(reader, start=2):
            ctx = f"{trace_path}:{row_no}"
            if "__extra__" in row:
                raise ValueError(f"{ctx}: unexpected extra CSV column(s): {row['__extra__']!r}")

            dt, is_aware = _parse_azure_timestamp(row["TIMESTAMP"], ctx)
            if tz_aware_flag is None:
                tz_aware_flag = is_aware
            elif tz_aware_flag != is_aware:
                raise ValueError(
                    f"{ctx}: mixed timezone-aware and naive TIMESTAMP values in the same Azure CSV file"
                )

            prompt_tokens = _parse_csv_int(row["ContextTokens"], "ContextTokens", ctx, min_value=0)
            output_tokens = _parse_csv_int(row["GeneratedTokens"], "GeneratedTokens", ctx, min_value=0)

            opt_session: str | None = None
            if session_col is not None:
                raw_session = row[session_col]
                if raw_session is None or raw_session.strip() == "":
                    raise ValueError(f"{ctx}: {session_col} is missing or empty")
                opt_session = raw_session.strip()

            opt_prefix: str | None = None
            if prefix_col is not None:
                raw_prefix = row[prefix_col]
                if raw_prefix is None:
                    raise ValueError(f"{ctx}: {prefix_col} column is missing value")
                opt_prefix = raw_prefix.strip()

            if prompt_tokens == 0 or output_tokens == 0:
                if zero_token_policy == "skip":
                    continue
                zero_field = "ContextTokens" if prompt_tokens == 0 else "GeneratedTokens"
                raise ValueError(
                    f"{ctx}: {zero_field} must be >= 1 for TraceRecord (pass zero_token_policy='skip' to drop)"
                )

            session_id = opt_session if opt_session is not None else f"azure-req-{data_idx:06d}"
            if opt_prefix is not None:
                prefix_hash = opt_prefix
            elif session_as_prefix and opt_session is not None:
                prefix_hash = f"sess:{opt_session}"
            else:
                prefix_hash = ""

            data_idx += 1
            pending.append((dt, session_id, prefix_hash, prompt_tokens, output_tokens))

    if not pending:
        return []

    min_ts = min(item[0] for item in pending)
    return [
        TraceRecord(
            timestamp_ms=max(0.0, (dt - min_ts).total_seconds() * 1000.0),
            session_id=session_id,
            prefix_hash=prefix_hash,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            expert_ids=None,
        )
        for dt, session_id, prefix_hash, prompt_tokens, output_tokens in pending
    ]


def load_imported_trace(
    path: str | Path,
    *,
    fmt: ImportTraceFormat = "auto",
    zero_token_policy: ZeroTokenPolicy = "error",
    mooncake_prefix_mode: MooncakePrefixMode = "full",
    mooncake_prefix_blocks: int = 1,
    mooncake_block_size: int = MOONCAKE_BLOCK_SIZE,
    mooncake_normalize_timestamps: bool = False,
    mooncake_validate_block_count: bool = False,
    azure_session_as_prefix: bool = False,
) -> list[TraceRecord]:
    """Auto-detect format and load Mooncake, Azure, or canonical JSONL/CSV traces."""
    resolved: DetectedTraceFormat
    if fmt == "auto":
        resolved = detect_trace_format(path)
    elif fmt in ("mooncake_jsonl", "azure_csv", "canonical_jsonl", "canonical_csv"):
        resolved = fmt
    else:
        raise ValueError(
            f"Unsupported import format {fmt!r}; expected 'auto', 'mooncake_jsonl', "
            "'azure_csv', 'canonical_jsonl', or 'canonical_csv'"
        )

    if resolved == "mooncake_jsonl":
        return load_mooncake_trace(
            path,
            prefix_mode=mooncake_prefix_mode,
            prefix_blocks=mooncake_prefix_blocks,
            block_size=mooncake_block_size,
            normalize_timestamps=mooncake_normalize_timestamps,
            validate_block_count=mooncake_validate_block_count,
            zero_token_policy=zero_token_policy,
        )
    if resolved == "azure_csv":
        return load_azure_trace(
            path,
            zero_token_policy=zero_token_policy,
            session_as_prefix=azure_session_as_prefix,
        )
    if resolved == "canonical_jsonl":
        return load_trace(path, fmt="jsonl")
    return load_trace(path, fmt="csv")


def compute_mooncake_prefix_reuse(
    records: Sequence[TraceRecord],
    *,
    block_size: int = MOONCAKE_BLOCK_SIZE,
) -> dict[str, float | int]:
    """Compute exact infinite-cache longest-prefix reuse from ``mc:`` block-hash records."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be an integer >= 1, got {block_size!r}")
    if not records:
        return {
            "num_requests": 0,
            "total_prompt_tokens": 0,
            "matched_prefix_tokens": 0,
            "prefix_hit_rate": 0.0,
            "shared_prefix_req_frac": 0.0,
        }

    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    root: dict[int, dict[int, Any]] = {}
    total_prompt = 0
    matched_total = 0
    reqs_with_hit = 0

    for rec in ordered:
        block_ids = decode_mooncake_prefix_hash(rec.prefix_hash)
        total_prompt += rec.prompt_tokens
        node = root
        matched = 0
        for block_idx, bid in enumerate(block_ids):
            next_node = node.get(bid)
            if next_node is None:
                break
            block_len = min(block_size, max(0, rec.prompt_tokens - block_idx * block_size))
            matched += block_len
            node = next_node
        if matched > 0:
            reqs_with_hit += 1
        matched_total += matched

        node = root
        for bid in block_ids:
            node = node.setdefault(bid, {})

    return {
        "num_requests": len(ordered),
        "total_prompt_tokens": total_prompt,
        "matched_prefix_tokens": matched_total,
        "prefix_hit_rate": matched_total / total_prompt if total_prompt > 0 else 0.0,
        "shared_prefix_req_frac": reqs_with_hit / len(ordered),
    }


def _build_block_tokens(
    block_ids: tuple[int, ...],
    prompt_tokens: int,
    block_size: int,
    session_id: str,
    req_id: int,
) -> tuple[int, ...]:
    tokens: list[int] = []
    for block_idx, bid in enumerate(block_ids):
        remaining = prompt_tokens - len(tokens)
        if remaining <= 0:
            break
        take = min(block_size, remaining)
        tokens.extend(_gen_token_ids(_stable_seed("mc_block", block_idx, bid), take, vocab_offset=1_000_000))
    if len(tokens) < prompt_tokens:
        tail_len = prompt_tokens - len(tokens)
        tokens.extend(_gen_token_ids(_stable_seed("mc_tail", session_id, req_id), tail_len, vocab_offset=100))
    return tuple(tokens)


def replay_mooncake_blocks(
    records: Sequence[TraceRecord],
    *,
    block_size: int = MOONCAKE_BLOCK_SIZE,
    mode: ServingMode = "disagg_kv_aware",
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    max_cache_tokens: int = 65536,
    prefill_tokens_per_ms: float = 32.0,
    prefill_chunk_tokens: int = 512,
    decode_step_ms: float = 12.0,
    decode_batch_slope_ms: float = 0.6,
    decode_max_batch: int = 64,
    kv_bytes_per_token_mb: float = 0.08,
    rdma_bw_gbps: float = 50.0,
    rdma_base_latency_ms: float = 0.15,
) -> ServingResult:
    """Replay ``mc:``-tagged records through :func:`pd_scheduler.simulate_serving` with block-level tokens.

    Unlike :func:`traces.replay_pd_serving`, which matches ``prefix_hash`` as an
    opaque string, this helper reconstructs per-block token IDs from the decoded
    Mooncake ``hash_ids`` chain so ``RadixPrefixCache`` captures partial shared
    prefixes when request tails diverge.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be an integer >= 1, got {block_size!r}")

    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    requests: list[Request] = []
    for req_id, rec in enumerate(ordered):
        if not isinstance(rec, TraceRecord):
            raise TypeError(f"records[{req_id}] must be a TraceRecord, got {type(rec).__name__}")
        block_ids = decode_mooncake_prefix_hash(rec.prefix_hash)
        token_ids = _build_block_tokens(block_ids, rec.prompt_tokens, block_size, rec.session_id, req_id)
        requests.append(
            Request(
                req_id=req_id,
                arrival_ms=rec.timestamp_ms,
                prompt_tokens=rec.prompt_tokens,
                output_tokens=rec.output_tokens,
                shared_prefix_id=rec.prefix_hash if rec.prefix_hash != "" else None,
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
    )


def generate_synthetic_mooncake_jsonl(
    path: str | Path,
    num_requests: int = 128,
    *,
    workload: MooncakeWorkload = "toolagent",
    block_size: int = MOONCAKE_BLOCK_SIZE,
    mean_arrival_rate_rps: float = 16.0,
    seed: int = 0,
) -> Path:
    """Write a **SYNTHETIC** Mooncake FAST'25-schema JSONL fixture (NOT a real production trace).

    Emits strictly ``timestamp``, ``input_length``, ``output_length``, and
    ``hash_ids`` with ``len(hash_ids) == ceil(input_length / block_size)``.
    Prompt/output length distributions are scaled synthetic lognormals for
    fast CPU-only analytical simulation, not downloaded Kimi/Mooncake data.
    """
    if isinstance(num_requests, bool) or not isinstance(num_requests, int) or num_requests < 0:
        raise ValueError(f"num_requests must be an integer >= 0, got {num_requests!r}")
    if workload not in ("toolagent", "conversation"):
        raise ValueError(f"Unsupported Mooncake synthetic workload {workload!r}; expected 'toolagent' or 'conversation'")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be an integer >= 1, got {block_size!r}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if workload == "toolagent":
        num_sys_prefixes = 4
        sys_block_len = 2
        shared_prefix_prob = 0.80
        turn_reuse_prob = 0.45
        prompt_log_mean, prompt_log_sigma = math.log(3200.0), 0.55
        output_log_mean, output_log_sigma = math.log(120.0), 0.75
        min_prompt, max_prompt = block_size * 3, block_size * 16
        min_output, max_output = 8, 1024
        burst_mult = 6.0
    else:
        num_sys_prefixes = 4
        sys_block_len = 2
        shared_prefix_prob = 0.65
        turn_reuse_prob = 0.35
        prompt_log_mean, prompt_log_sigma = math.log(4800.0), 0.50
        output_log_mean, output_log_sigma = math.log(240.0), 0.70
        min_prompt, max_prompt = block_size * 3, block_size * 20
        min_output, max_output = 16, 1536
        burst_mult = 5.0

    timestamps = _sample_mmbp_timestamps_ms(
        rng,
        num_requests,
        mean_arrival_rate_rps=mean_arrival_rate_rps,
        burst_rate_multiplier=burst_mult,
        burst_mean_stay_reqs=16.0,
        idle_mean_stay_reqs=8.0,
    )

    next_block_id = 1
    sys_prefixes: list[list[int]] = []
    for _ in range(num_sys_prefixes):
        sys_prefixes.append(list(range(next_block_id, next_block_id + sys_block_len)))
        next_block_id += sys_block_len

    p_weights = np.arange(1, num_sys_prefixes + 1, dtype=np.float64) ** (-0.9)
    sys_probs = p_weights / p_weights.sum()
    recent_chains: list[list[int]] = []

    with out_path.open("w", encoding="utf-8") as fh:
        for req_id in range(num_requests):
            ts_int = int(round(timestamps[req_id]))
            input_len = int(
                np.clip(round(float(rng.lognormal(prompt_log_mean, prompt_log_sigma))), min_prompt, max_prompt)
            )
            output_len = int(
                np.clip(round(float(rng.lognormal(output_log_mean, output_log_sigma))), min_output, max_output)
            )
            n_blocks = math.ceil(input_len / block_size)

            # Build cumulative prefix-tree hash_ids matching Mooncake FAST'25 structure.
            if recent_chains and rng.random() < turn_reuse_prob:
                base = recent_chains[int(rng.integers(0, len(recent_chains)))]
                reuse_k = min(len(base), max(1, n_blocks - 1))
                prefix_chain = base[:reuse_k]
            elif rng.random() < shared_prefix_prob:
                chosen = sys_prefixes[int(rng.choice(num_sys_prefixes, p=sys_probs))]
                prefix_chain = chosen[: min(len(chosen), n_blocks)]
            else:
                prefix_chain = []

            suffix_count = n_blocks - len(prefix_chain)
            suffix_chain = list(range(next_block_id, next_block_id + suffix_count))
            next_block_id += suffix_count
            hash_ids = prefix_chain + suffix_chain

            if len(hash_ids) >= sys_block_len + 1:
                recent_chains.append(hash_ids[:-1])
                if len(recent_chains) > 12:
                    recent_chains.pop(0)

            payload = {
                "timestamp": ts_int,
                "input_length": input_len,
                "output_length": output_len,
                "hash_ids": hash_ids,
            }
            fh.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    return out_path


def generate_synthetic_azure_csv(
    path: str | Path,
    num_requests: int = 128,
    *,
    workload: AzureWorkload = "conversation",
    include_optional_columns: bool = False,
    start_timestamp_iso: str = "2023-11-16T18:15:00+00:00",
    mean_arrival_rate_rps: float = 16.0,
    seed: int = 0,
) -> Path:
    """Write a **SYNTHETIC** Azure LLM Inference-schema CSV fixture (NOT a real production trace).

    By default emits strictly the public 3-column schema (``TIMESTAMP``,
    ``ContextTokens``, ``GeneratedTokens``) with mixed whole-second and 7-digit
    fractional-second UTC ISO-8601 timestamps. When
    ``include_optional_columns=True``, appends synthetic ``SessionId`` and
    ``PrefixHash`` columns (absent from the public 3-column Azure releases).
    Lognormal medians echo published Splitwise/Azure 2023 medians only; the
    generated rows are synthetic, not downloaded Azure data.
    """
    if isinstance(num_requests, bool) or not isinstance(num_requests, int) or num_requests < 0:
        raise ValueError(f"num_requests must be an integer >= 0, got {num_requests!r}")
    if workload not in ("code", "conversation"):
        raise ValueError(f"Unsupported Azure synthetic workload {workload!r}; expected 'code' or 'conversation'")

    start_dt, _ = _parse_azure_timestamp(start_timestamp_iso, "generate_synthetic_azure_csv")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if workload == "code":
        prompt_log_mean, prompt_log_sigma = math.log(1500.0), 0.65
        output_log_mean, output_log_sigma = math.log(13.0), 1.00
        min_prompt, max_prompt = 64, 8192
        min_output, max_output = 1, 512
        burst_mult = 5.5
    else:
        prompt_log_mean, prompt_log_sigma = math.log(1020.0), 0.65
        output_log_mean, output_log_sigma = math.log(129.0), 0.85
        min_prompt, max_prompt = 64, 8192
        min_output, max_output = 4, 1024
        burst_mult = 6.0

    timestamps = _sample_mmbp_timestamps_ms(
        rng,
        num_requests,
        mean_arrival_rate_rps=mean_arrival_rate_rps,
        burst_rate_multiplier=burst_mult,
        burst_mean_stay_reqs=16.0,
        idle_mean_stay_reqs=8.0,
    )

    fieldnames = list(AZURE_REQUIRED_COLUMNS)
    if include_optional_columns:
        fieldnames.extend(["SessionId", "PrefixHash"])
    shared_prefixes = [f"azure-sys-{i}" for i in range(4)]
    meta_rng = np.random.default_rng(_stable_seed("azure_meta", seed))

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for req_id in range(num_requests):
            dt = start_dt + timedelta(milliseconds=timestamps[req_id])
            if dt.microsecond == 0:
                ts_str = dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
            else:
                ts_str = f"{dt.strftime('%Y-%m-%d %H:%M:%S')}.{dt.microsecond:06d}0+00:00"

            ctx_tokens = int(
                np.clip(round(float(rng.lognormal(prompt_log_mean, prompt_log_sigma))), min_prompt, max_prompt)
            )
            gen_tokens = int(
                np.clip(round(float(rng.lognormal(output_log_mean, output_log_sigma))), min_output, max_output)
            )
            row: dict[str, Any] = {
                "TIMESTAMP": ts_str,
                "ContextTokens": ctx_tokens,
                "GeneratedTokens": gen_tokens,
            }
            if include_optional_columns:
                row["SessionId"] = f"tenant-{int(meta_rng.integers(0, 16)):03d}"
                row["PrefixHash"] = (
                    shared_prefixes[int(meta_rng.integers(0, len(shared_prefixes)))] if meta_rng.random() < 0.75 else ""
                )
            writer.writerow(row)
    return out_path


@dataclass(frozen=True)
class _ReplayRow:
    label: str
    mode: ServingMode
    result: ServingResult


def run_benchmark() -> str:
    """Replay synthetic Mooncake-schema and Azure-schema fixtures through P/D serving.

    All numbers are analytical simulation on synthetic schema-faithful fixtures,
    not hardware measurement and not real downloaded production traces.
    """
    torch.set_num_threads(1)

    num_requests = 128
    max_cache_tokens = 65536

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        mc_tool_path = generate_synthetic_mooncake_jsonl(
            tmp_dir / "synthetic_mooncake_toolagent.jsonl",
            num_requests=num_requests,
            workload="toolagent",
            seed=0,
        )
        mc_conv_path = generate_synthetic_mooncake_jsonl(
            tmp_dir / "synthetic_mooncake_conversation.jsonl",
            num_requests=num_requests,
            workload="conversation",
            seed=1,
        )
        az_code_path = generate_synthetic_azure_csv(
            tmp_dir / "synthetic_azure_code.csv",
            num_requests=num_requests,
            workload="code",
            include_optional_columns=False,
            seed=2,
        )
        az_conv_path = generate_synthetic_azure_csv(
            tmp_dir / "synthetic_azure_conversation.csv",
            num_requests=num_requests,
            workload="conversation",
            include_optional_columns=False,
            seed=3,
        )
        az_opt_path = generate_synthetic_azure_csv(
            tmp_dir / "synthetic_azure_conv_opt_cols.csv",
            num_requests=num_requests,
            workload="conversation",
            include_optional_columns=True,
            seed=3,
        )

        mc_tool_fmt = detect_trace_format(mc_tool_path)
        mc_conv_fmt = detect_trace_format(mc_conv_path)
        az_code_fmt = detect_trace_format(az_code_path)
        az_conv_fmt = detect_trace_format(az_conv_path)
        az_opt_fmt = detect_trace_format(az_opt_path)

        mc_tool_full = load_imported_trace(mc_tool_path, mooncake_validate_block_count=True)
        mc_tool_lead = load_mooncake_trace(
            mc_tool_path, prefix_mode="leading", prefix_blocks=2, validate_block_count=True
        )
        mc_conv_full = load_imported_trace(mc_conv_path, mooncake_validate_block_count=True)
        mc_conv_lead = load_mooncake_trace(
            mc_conv_path, prefix_mode="leading", prefix_blocks=2, validate_block_count=True
        )
        az_code = load_imported_trace(az_code_path)
        az_conv = load_imported_trace(az_conv_path)
        az_opt = load_imported_trace(az_opt_path)

    summary_items = [
        ("Mooncake-schema toolagent (`full`)", mc_tool_fmt, summarize_trace(mc_tool_full)),
        ("Mooncake-schema toolagent (`leading=2`)", mc_tool_fmt, summarize_trace(mc_tool_lead)),
        ("Mooncake-schema conversation (`full`)", mc_conv_fmt, summarize_trace(mc_conv_full)),
        ("Mooncake-schema conversation (`leading=2`)", mc_conv_fmt, summarize_trace(mc_conv_lead)),
        ("Azure-schema code (3-col)", az_code_fmt, summarize_trace(az_code)),
        ("Azure-schema conversation (3-col)", az_conv_fmt, summarize_trace(az_conv)),
        ("Azure-schema conversation (+opt cols)", az_opt_fmt, summarize_trace(az_opt)),
    ]

    mc_tool_exact = compute_mooncake_prefix_reuse(mc_tool_full)
    mc_conv_exact = compute_mooncake_prefix_reuse(mc_conv_full)

    replay_rows: list[_ReplayRow] = []
    replay_specs: list[tuple[str, list[TraceRecord], int | None]] = [
        ("Mooncake-schema toolagent (`full` -> `replay_pd_serving`)", mc_tool_full, None),
        ("Mooncake-schema toolagent (`leading=2` -> `replay_pd_serving`)", mc_tool_lead, 1024),
        ("Mooncake-schema conversation (`leading=2` -> `replay_pd_serving`)", mc_conv_lead, 1024),
        ("Azure-schema code (3-col -> `replay_pd_serving`)", az_code, None),
        ("Azure-schema conversation (3-col -> `replay_pd_serving`)", az_conv, None),
        ("Azure-schema conversation (+opt cols -> `replay_pd_serving`)", az_opt, 512),
    ]
    for label, recs, shared_tok in replay_specs:
        for mode in ("colocated_rr", "disagg_kv_aware"):
            res = replay_pd_serving(
                recs,
                mode=mode,
                num_prefill_workers=2,
                num_decode_workers=2,
                shared_prefix_tokens=shared_tok,
                max_cache_tokens=max_cache_tokens,
            )
            replay_rows.append(_ReplayRow(label=label, mode=mode, result=res))

    for label, recs in (
        ("Mooncake-schema toolagent (`replay_mooncake_blocks`)", mc_tool_full),
        ("Mooncake-schema conversation (`replay_mooncake_blocks`)", mc_conv_full),
    ):
        for mode in ("colocated_rr", "disagg_kv_aware"):
            res = replay_mooncake_blocks(
                recs,
                mode=mode,
                num_prefill_workers=2,
                num_decode_workers=2,
                max_cache_tokens=max_cache_tokens,
            )
            replay_rows.append(_ReplayRow(label=label, mode=mode, result=res))

    summary_lines = "\n".join(
        f"| {label} | `{fmt}` | {s['num_requests']} | {s['unique_prefixes']} | "
        f"{s['shared_prefix_req_frac'] * 100:.1f}% | {s['iat_mean_ms']:.2f} | {s['iat_cv']:.2f} | "
        f"{s['prompt_p50']:.0f} / {s['prompt_p95']:.0f} / {s['prompt_max']} | "
        f"{s['output_p50']:.0f} / {s['output_p95']:.0f} / {s['output_max']} |"
        for label, fmt, s in summary_items
    )
    replay_lines = "\n".join(
        f"| {row.label} · `{row.mode}` | {row.result.prefix_hit_rate * 100:.1f}% | "
        f"{row.result.ttft_p50_ms:.2f} | {row.result.ttft_p99_ms:.2f} | "
        f"{row.result.tpot_p50_ms:.2f} | {row.result.tpot_p99_ms:.2f} | "
        f"{row.result.throughput_tok_s:.1f} | {row.result.mean_kv_transfer_ms:.2f} |"
        for row in replay_rows
    )

    return "\n".join(
        [
            "### Trace Importer Replay Benchmark (analytical simulation on synthetic schema-faithful fixtures, not hardware measurement)",
            "",
            f"Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
            f"`PyTorch {torch.__version__}`, `NumPy {np.__version__}`, CPU-only, 1 thread.",
            "",
            "> All fixtures below are **synthetic schema-faithful fixtures**, NOT real downloaded Mooncake or Azure production traces.",
            "",
            "#### Imported Fixture Summary",
            "",
            "| Fixture | Detected Format | Requests | Unique Prefixes | Shared Req % | IAT Mean (ms) | IAT CV | Prompt p50 / p95 / max | Output p50 / p95 / max |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            summary_lines,
            "",
            "#### Infinite-Cache Mooncake Block-Prefix Reuse (from decoded `mc:` `hash_ids`)",
            "",
            "| Fixture | Total Prompt Tokens | Matched Prefix Tokens | Block-Prefix Hit | Requests With Hit |",
            "|---|---:|---:|---:|---:|",
            f"| Mooncake-schema toolagent | {mc_tool_exact['total_prompt_tokens']} | "
            f"{mc_tool_exact['matched_prefix_tokens']} | {mc_tool_exact['prefix_hit_rate'] * 100:.1f}% | "
            f"{mc_tool_exact['shared_prefix_req_frac'] * 100:.1f}% |",
            f"| Mooncake-schema conversation | {mc_conv_exact['total_prompt_tokens']} | "
            f"{mc_conv_exact['matched_prefix_tokens']} | {mc_conv_exact['prefix_hit_rate'] * 100:.1f}% | "
            f"{mc_conv_exact['shared_prefix_req_frac'] * 100:.1f}% |",
            "",
            f"#### P/D Serving Replay (`2P + 2D` vs. `4` Colocated, `max_cache_tokens={max_cache_tokens}`)",
            "",
            "| Fixture · Mode | Prefix Hit | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Throughput (tok/s) | Mean KV Xfer (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            replay_lines,
        ]
    )
