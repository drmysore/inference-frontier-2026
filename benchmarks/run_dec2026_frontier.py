"""Reproducible CPU benchmark suite for Dec 14–22, 2026 inference breakthroughs.

Runs:
  1. Spec-MK (arXiv:2612.30452) + Adaptive Progressive 2/3/4-Bit MoE (arXiv:2612.31103)
  2. SealKV (arXiv:2612.02036) + DEFECT (arXiv:2612.22714) + KV-Cheese (arXiv:2612.22802)
  3. Ville-Certified e-Process Stopping (arXiv:2612.04034) + ARCA (arXiv:2612.31065) +
     TrieDecision (arXiv:2612.30851)
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import platform
import time
import torch

from inference_frontier.dec2026_kv_compression import run_dec2026_kv_benchmarks
from inference_frontier.dec2026_reasoning_control import run_dec2026_reasoning_benchmarks
from inference_frontier.dec2026_spec_moe import run_dec2026_spec_moe_benchmarks


def _to_serializable(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_serializable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return float(obj)


def run_all_dec2026_inference(seed: int = 42, save_json: Path | None = None) -> dict[str, object]:
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    print("[1/3] Running Spec-MK + Adaptive Progressive 2/3/4-Bit MoE benchmarks...")
    t0 = time.perf_counter()
    spec_moe = run_dec2026_spec_moe_benchmarks(seed=seed)
    t_spec = time.perf_counter() - t0
    print(f"      Done in {t_spec:.2f}s")

    print("[2/3] Running SealKV + DEFECT + KV-Cheese benchmarks...")
    t0 = time.perf_counter()
    kv_comp = run_dec2026_kv_benchmarks(seed=seed)
    t_kv = time.perf_counter() - t0
    print(f"      Done in {t_kv:.2f}s")

    print("[3/3] Running Sequential e-Process Stopping + ARCA + TrieDecision benchmarks...")
    t0 = time.perf_counter()
    reasoning = run_dec2026_reasoning_benchmarks(seed=seed)
    t_reason = time.perf_counter() - t0
    print(f"      Done in {t_reason:.2f}s")

    total = time.perf_counter() - t_start
    payload = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "seed": seed,
            "total_elapsed_s": round(total, 2),
        },
        "spec_mk_and_adaptive_moe": _to_serializable(spec_moe),
        "kv_compression_and_eviction": _to_serializable(kv_comp),
        "reasoning_control_and_triedecision": _to_serializable(reasoning),
        "timings_s": {
            "spec_moe": round(t_spec, 2),
            "kv_compression": round(t_kv, 2),
            "reasoning_control": round(t_reason, 2),
            "total": round(total, 2),
        },
    }
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved measured Dec 2026 results to {save_json} (total {total:.2f}s)")
    return payload


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "dec2026_frontier_results.json"
    run_all_dec2026_inference(seed=42, save_json=out_path)
