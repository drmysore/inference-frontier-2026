"""Real prompt-trace and MoE router-trace replay loaders (JSONL / CSV).

Loads external serving traces with schema:
    (timestamp_ms, session_id, prefix_hash, prompt_tokens, output_tokens)
and optional MoE expert traces with schema:
    expert_ids (JSON list of ints or semicolon/space-separated ints in CSV)
into the exact ``Request`` / ``list[list[int]]`` types consumed by
``simulate_serving`` and ``simulate_moe_tiering`` without modifying generators.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from inference_frontier.pd_scheduler import Request, _gen_tokens, _stable_seed


def _parse_int_list(raw: Any) -> list[int]:
    if isinstance(raw, list):
        return [int(v) for v in raw]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            return [int(v) for v in json.loads(text)]
        sep = ";" if ";" in text else ("," if "," in text else None)
        parts = text.split(sep) if sep is not None else text.split()
        return [int(p.strip()) for p in parts if p.strip()]
    raise ValueError(f"Cannot parse expert_ids from {raw!r}")


def _read_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl" or suffix == ".ndjson":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                records.append(obj)
        return records
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected JSON list of trace records")
        return data
    raise ValueError(f"Unsupported trace extension {suffix!r}; expected .jsonl, .csv, or .json")


def load_serving_trace(
    path: str | Path,
    *,
    shared_prefix_ratio: float = 0.75,
) -> list[Request]:
    """Load a prompt-serving trace from JSONL, JSON, or CSV into ``list[Request]``.

    Required fields per record:
      - ``timestamp_ms`` (float >= 0)
      - ``prompt_tokens`` (int > 0)
      - ``output_tokens`` (int > 0)
    Optional fields:
      - ``session_id`` (str | int)
      - ``prefix_hash`` (str | int; takes precedence over ``session_id`` for prefix sharing)
      - ``prefix_tokens`` (int; explicit shared prefix token count if present)
      - ``req_id`` (int; defaults to 0-based row index)
    """
    p = Path(path)
    records = _read_records(p)
    if not records:
        return []

    requests: list[Request] = []
    # Normalize timestamps relative to minimum arrival if timestamps are epoch-like (> 0)
    raw_ts = [float(r["timestamp_ms"]) for r in records]
    t0 = min(raw_ts)

    for idx, rec in enumerate(records):
        req_id = int(rec.get("req_id", idx))
        arrival_ms = max(0.0, float(rec["timestamp_ms"]) - t0)
        prompt_tokens = int(rec["prompt_tokens"])
        output_tokens = int(rec["output_tokens"])
        prefix_key = rec.get("prefix_hash")
        if prefix_key in (None, ""):
            prefix_key = rec.get("session_id")
        if prefix_key in (None, ""):
            prefix_key = None

        token_ids: tuple[int, ...] | None = None
        if prefix_key is not None:
            if rec.get("prefix_tokens") not in (None, ""):
                shared_len = max(0, min(prompt_tokens, int(rec["prefix_tokens"])))
            else:
                shared_len = max(0, min(prompt_tokens, int(prompt_tokens * shared_prefix_ratio)))
            suffix_len = prompt_tokens - shared_len
            prefix_toks = _gen_tokens(
                _stable_seed("trace_prefix", prefix_key), shared_len, vocab_offset=2_000_000
            )
            suffix_toks = _gen_tokens(
                _stable_seed("trace_suffix", req_id, prefix_key), suffix_len, vocab_offset=100
            )
            token_ids = tuple(prefix_toks + suffix_toks)

        requests.append(
            Request(
                req_id=req_id,
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                shared_prefix_id=prefix_key,
                token_ids=token_ids,
            )
        )

    requests.sort(key=lambda r: (r.arrival_ms, r.req_id))
    return requests


def load_moe_trace(path: str | Path) -> list[list[int]]:
    """Load a per-token MoE router trace from JSONL, JSON, or CSV.

    Each record must expose ``expert_ids`` (JSON list or delimited string).
    """
    p = Path(path)
    records = _read_records(p)
    trace: list[list[int]] = []
    for rec in records:
        if "expert_ids" not in rec or rec["expert_ids"] in (None, ""):
            continue
        experts = _parse_int_list(rec["expert_ids"])
        if experts:
            trace.append(experts)
    return trace
