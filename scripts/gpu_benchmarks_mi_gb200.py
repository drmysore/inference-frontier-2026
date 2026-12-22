#!/usr/bin/env python3
"""Self-contained GPU benchmark harness for NVIDIA GB200/B200/H100 (CUDA) and AMD MI300X/MI350X (ROCm).

Run on a GPU server to measure:
  1. Packed 4-bit NVFP4 Triton dequant+GEMV effective memory bandwidth (GB/s) vs. FP16 GEMV
  2. MLA Matrix-Absorbed vs. Decompressed latency and memory footprint
  3. DFlash parallel block drafter forward latency vs. serial drafting

Usage:
    PYTHONPATH=src python3 scripts/gpu_benchmarks_mi_gb200.py --n 8192 --k 8192 --iters 200
"""

from __future__ import annotations

import argparse
import json
import time
import torch
import torch.nn.functional as F

from inference_frontier import (
    DFlashBlockDrafter,
    HAS_TRITON,
    MLAAttention,
    dequantize_nvfp4,
    fused_rmsnorm_residual_quant,
    nvfp4_gemv,
    pack_nvfp4_linear_weight,
    quantize_nvfp4,
    unfused_rmsnorm_residual_quant,
)


def detect_accelerator() -> dict[str, str]:
    if not torch.cuda.is_available():
        return {"backend": "cpu", "device": "CPU-only (run on NVIDIA GB200/H100 or AMD MI300X/MI350X)"}
    name = torch.cuda.get_device_name(0)
    is_rocm = getattr(torch.version, "hip", None) is not None
    backend = f"ROCm {torch.version.hip}" if is_rocm else f"CUDA {torch.version.cuda}"
    cap = torch.cuda.get_device_capability(0)
    return {
        "backend": backend,
        "device": name,
        "capability": f"SM{cap[0]}{cap[1]}" if not is_rocm else f"gfx-cap-{cap[0]}.{cap[1]}",
        "triton": str(HAS_TRITON),
    }


def bench_cuda_fn(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / float(iters)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    accel = detect_accelerator()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Accelerator: {json.dumps(accel)}")

    # 1. NVFP4 Packed GEMV vs FP16 GEMV
    w_fp32 = torch.randn((args.n, args.k), device="cpu")
    w_packed = pack_nvfp4_linear_weight(w_fp32, block_size=16)
    w_packed.packed_indices = w_packed.packed_indices.to(device)
    w_packed.block_scales = w_packed.block_scales.to(device)
    w_packed.global_scale = w_packed.global_scale.to(device)

    w_fp16 = w_fp32.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    x = torch.randn((args.k,), device=device, dtype=w_fp16.dtype)

    nvfp4_ms = bench_cuda_fn(lambda: nvfp4_gemv(x, w_packed), warmup=10, iters=args.iters)
    fp16_ms = bench_cuda_fn(lambda: F.linear(x, w_fp16), warmup=10, iters=args.iters)

    nvfp4_bytes = w_packed.hardware_storage_bytes + x.numel() * x.element_size() + args.n * 4
    fp16_bytes = w_fp16.numel() * w_fp16.element_size() + x.numel() * x.element_size() + args.n * x.element_size()
    nvfp4_gbps = (nvfp4_bytes / 1e9) / (nvfp4_ms / 1e3)
    fp16_gbps = (fp16_bytes / 1e9) / (fp16_ms / 1e3)

    # Parity check
    y_nv = nvfp4_gemv(x.float(), w_packed).float().cpu()
    y_ref = F.linear(x.float().cpu(), dequantize_nvfp4(quantize_nvfp4(w_fp32, block_size=16)))
    rel_l2 = float(torch.linalg.vector_norm(y_nv - y_ref).item() / max(torch.linalg.vector_norm(y_ref).item(), 1e-12))

    # 2. MLA absorbed vs decompressed
    mla = MLAAttention(d_model=512, n_heads=16, kv_lora_rank=128, qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32).to(device)
    x_mla = torch.randn((1, 128, 512), device=device)
    with torch.no_grad():
        mla_abs_ms = bench_cuda_fn(lambda: mla.forward_absorbed(x_mla), warmup=5, iters=30)
        mla_dec_ms = bench_cuda_fn(lambda: mla.forward_decompressed(x_mla), warmup=5, iters=30)

    # 3. DFlash parallel drafter
    drafter = DFlashBlockDrafter(vocab_size=4096, d_model=256, block_size=8, num_layers=4, num_heads=8).to(device)
    d_toks = torch.randint(0, 4096, (1, 8), device=device)
    t_ctx = torch.randn((1, 64, 256), device=device)
    with torch.no_grad():
        dflash_ms = bench_cuda_fn(lambda: drafter(d_toks, t_ctx), warmup=5, iters=30)

    # 4. Fused vs. Unfused Residual + RMSNorm (Triton GPU kernel when available)
    rn_x = torch.randn((512, args.k), device=device, dtype=w_fp16.dtype)
    rn_res = torch.randn((512, args.k), device=device, dtype=w_fp16.dtype)
    rn_w = torch.ones((args.k,), device=device, dtype=w_fp16.dtype)
    fused_rn_ms = bench_cuda_fn(lambda: fused_rmsnorm_residual_quant(rn_x, rn_res, rn_w, quant="none"), warmup=5, iters=30)
    unfused_rn_ms = bench_cuda_fn(lambda: unfused_rmsnorm_residual_quant(rn_x, rn_res, rn_w, quant="none"), warmup=5, iters=30)

    report = {
        "accelerator": accel,
        "gemv_shape": [args.n, args.k],
        "nvfp4_ms": round(nvfp4_ms, 4),
        "fp16_ms": round(fp16_ms, 4),
        "nvfp4_effective_gbps": round(nvfp4_gbps, 2),
        "fp16_effective_gbps": round(fp16_gbps, 2),
        "nvfp4_rel_l2_vs_eager": rel_l2,
        "mla_absorbed_ms": round(mla_abs_ms, 4),
        "mla_decompressed_ms": round(mla_dec_ms, 4),
        "dflash_block8_ms": round(dflash_ms, 4),
        "fused_add_rmsnorm_ms": round(fused_rn_ms, 4),
        "unfused_add_rmsnorm_ms": round(unfused_rn_ms, 4),
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
