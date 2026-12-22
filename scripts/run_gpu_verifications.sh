#!/usr/bin/env bash
# Hardware verification runner for AMD MI300X/MI350X (ROCm), NVIDIA GB200/B200/H100 (CUDA),
# and Apple Silicon (macOS Metal/Swift) machines.
set -euo pipefail

echo "=== 1. inference-frontier-2026 GPU Benchmarks (MI300X/MI350X ROCm or GB200/B200/H100 CUDA) ==="
PYTHONPATH=src python3 scripts/gpu_benchmarks_mi_gb200.py --n 8192 --k 8192 --iters 200 --json-out gpu_bench_results.json

echo ""
echo "=== 2. Optional Repo-Specific Hardware Verification Commands ==="
cat <<'CMDS'
# NVIDIA GB200/B200/H100 (CUDA) or AMD MI300X/MI350X (ROCm):
#   Strata (fix/issue-10724-lm-staging-ring):
#     git clone -b fix/issue-10724-lm-staging-ring https://github.com/drmysore/Strata.git
#     cmake --preset cuda-compile && cmake --build build/cuda-compile   # or hip-compile on AMD MI
#   basalt (fix/sampling-validate-bypass):
#     git clone -b fix/sampling-validate-bypass https://github.com/drmysore/basalt.git
#     cmake -B build && cmake --build build --target basalt-serve sampling_validate_test
#
# Apple Silicon (macOS / Metal / Swift):
#   turbo-fieldfare (fix/tool-validation-error-wrapping):
#     swift build -c release && Scripts/test.sh --filter OpenAIValidationTests
#   omlx (fix/issue-6844-profile-clear-lora-adapter):
#     cd apps/omlx-mac && swift test --filter ModelSettingsScreenVMTests
#   splash (fix/sparse-kv-memory-overflow):
#     make check
CMDS
