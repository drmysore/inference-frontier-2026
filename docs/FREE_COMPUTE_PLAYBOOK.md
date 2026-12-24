# Free & Local Compute Playbook (`inference-frontier-2026`)

> **Verification date:** December 24, 2026. All specs, quotas, prices, and software versions below are drawn from the official URLs cited in [Sources & Verification Log](#sources--verification-log) (plus flagged community/announcement sources where static docs lag). Cloud quotas and per-hour rates change without notice; where a provider does not publish a fixed quota, it is explicitly marked **unpublished / dynamic**.

This playbook is an immediately executable guide for running GPU and TPU follow-up experiments for `drmysore/inference-frontier-2026` across:

1. **Local workstation:** NVIDIA **RTX A6000** (48 GB GDDR6 ECC, Ampere `sm_86`)
2. **Free Google Colab:** single **T4** (`sm_75`) or **TPU `v5e-1`**
3. **Free Kaggle Notebooks:** **`GPU T4 x2`** (2 × 16 GB `sm_75`) or **TPU `v5e-8`** (8 × 16 GiB HBM)
4. **Other free tiers (brief):** Hugging Face ZeroGPU, Lightning AI, Modal Starter, Paperspace Gradient Free
5. **Low-cost burst GPUs:** L4, A100, H100, H200, **RTX PRO 6000 Blackwell (`sm_120`)**, B200

---

## 1. Hardware & Tier Comparison (Verified Dec 2026)

### 1.1 Accelerator Specs That Matter for This Repo

| Accelerator | Arch / CC | Memory (Nominal / Usable Note) | Mem BW | Dense BF16 / FP16 | Native FP8 TC | Native FP4 (`E2M1`) TC | Triton Upstream Support |
|---|---|---|---|---|---|---|---|
| **RTX A6000** (local) | Ampere `sm_86` | 48 GB GDDR6 ECC (384-bit) | 768 GB/s | 154.8 TFLOPS (FP32 acc; 309.7 sparse) | **No** (emulated / W8A16) | **No** (emulated / W4A16) | **Yes** (`CC >= 8.0`) |
| **Tesla T4** (Colab / Kaggle) | Turing `sm_75` | 16 GB GDDR6 (~15 GiB usable) | 320 GB/s | FP16 only (~65 TFLOPS); no native BF16 TC | **No** | **No** | **Caveat** (upstream floor is `CC 8.0+`) |
| **NVIDIA L4** (burst / Colab paid) | Ada `sm_89` | 24 GB GDDR6 (72 W) | 300 GB/s | 121 TFLOPS (242 sparse) | **Yes** (242.5 dense / 485 sparse) | **No** | **Yes** (`CC >= 8.0`) |
| **A100 80 GB** (PCIe / SXM) | Ampere `sm_80` | 80 GB HBM2e | 1,935 / 2,039 GB/s | 312 TFLOPS (624 sparse) | **No** | **No** | **Yes** (`CC >= 8.0`) |
| **H100** (SXM / NVL) | Hopper `sm_90` | 80 GB / 94 GB HBM3 | 3.35 / 3.9 TB/s | 989 / 835 TFLOPS (1,979 / 1,671 sparse) | **Yes** (1,979 / 1,671 dense; 3,958 / 3,341 sparse) | **No** | **Yes** (`CC >= 8.0`) |
| **RTX PRO 6000 Blackwell** (Server / WS) | Blackwell `sm_120` | 96 GB GDDR7 ECC | 1,597 / 1,792 GB/s | ~1,007.6 TFLOPS FP16/BF16 (WS datasheet; Server listed at 960 BF16 in Colab notes) | **Yes** | **Yes** (inference `sm_120`; TE FP4 *training* is `sm_100`/`sm_103` only) | **Yes** (`CC >= 8.0`, CUDA 12.8+) |
| **B200** (HGX SXM) | Blackwell `sm_100` | 180 GB exposed (192 GB die) HBM3e | ~7.7–8.0 TB/s | 2,250 TFLOPS (4,500 sparse) | **Yes** (4,500 dense) | **Yes** (9,000 dense; 18,000 sparse) | **Yes** (`CC >= 8.0`, CUDA 12.8+) |
| **TPU `v5e`** (`v5e-1` / `v5e-8`) | TPU v5e | 16 GiB HBM / chip (`128 GiB` on `v5e-8`) | 819 GB/s / chip (800–819 in GCP docs) | 197 TFLOPs / chip (`393` INT8 TOPs) | **No 2× FP8 speedup** (GCP table lists 197 TFLOPs for both BF16 & FP8) | **No** | N/A (use JAX / Pallas / `TorchTPU`) |
| **TPU `v6e`** (Trillium) | TPU v6e | 32 GB phys (`31.25 GiB` usable) / chip | 1,638 GB/s / chip | 918 TFLOPs / chip (`1,836` INT8 TOPs) | N/A in chip table (see GCP `v6e` docs; Ironwood TPU7x adds 2× FP8) | **No** | N/A (use JAX / Pallas / `TorchTPU`) |

> **Critical precision distinction for this repo:**
> - **RTX A6000 (`sm_86`)** is Ampere: it has **native BF16, TF32, INT8, and INT4** Tensor Cores, but **NO native FP8 (`E4M3`/`E5M2`) or FP4 (`E2M1`) Tensor Cores**. You *can* store packed 4-bit `NVFP4`/`MXFP4`/`MixFP4` or 8-bit `FP8` weights/KV in its 48 GB VRAM to test memory bandwidth and numerical parity, and dequantize inside a Triton/CUDA kernel into FP16/BF16/FP32 compute — **do not** report A6000 latency as native FP8/FP4 Tensor Core throughput.
> - **Native FP8** starts at Ada **`sm_89`** (L4, RTX 4090, L40S, RTX 6000 Ada) and Hopper **`sm_90`** (H100, H200).
> - **Native FP4 (`E2M1` microscaling / `NVFP4`)** requires Blackwell **`sm_100`** (B200/GB200, `sm_103` B300) or **`sm_120`** (RTX PRO 6000 Blackwell, RTX 50 series). **Note:** binaries/kernels compiled for `sm_120` do **not** run as-is on `sm_100`/`sm_103`, and NVIDIA Transformer Engine FP4 *training* targets `sm_100`/`sm_103` only.

### 1.2 Free & Low-Cost Platform Quotas

| Platform | Free Hardware | Published Quota / Session Limit | Storage & Persistence | Caveats |
|---|---|---|---|---|
| **Local RTX A6000** | 1× RTX A6000 48 GB | Unlimited (electricity only) | Full local NVMe | No native FP8/FP4 TCs; check driver branch for CUDA 13.2 (R595+) |
| **Google Colab (Free)** | Single **T4** or **TPU `v5e-1`** *(v2-8 retired Sep 2025)* | **Unpublished / dynamic** usage limits & idle timeout; max **12 h** session (subject to availability) | Ephemeral `/content`; Drive mount (`drive.mount`) | SSH shells, remote proxies, web UIs bypassing notebook, distributed workers, and multi-account circumvention are **disallowed** on free tier |
| **Google Colab (Paid)** | Adds **L4**, **A100** (40/80 GB), **H100**, **G4 (RTX PRO 6000 Blackwell 96 GB)** | Pay As You Go: **$9.99 / 100 CU**, **$49.99 / 500 CU**; Pro+: **$49.99/mo (600 CU, 24 h background exec)**. Exact CU/hr burn rates are **not stably published** | Same; CU expire after 90 days | Hardware availability not guaranteed even with CU balance; eligible Google AI plans also bundle CU |
| **Kaggle Notebooks (Free)** | **`GPU T4 x2`** *(single P100 retired Sep 15, 2026)*; **TPU `v5e-8`** *(replaced v3-8 in live UI)* | GPU: **"30 hours or sometimes higher"** per week (resets weekly; community reports Sat 00:00 UTC). TPU: **up to 20 h/week**. Max **12 h** (CPU/GPU) or **9 h** (TPU) per session; **60 min** interactive idle timeout | **20 GB** auto-saved `/kaggle/working` per saved version; scratchpad ephemeral | Static docs pages still mention legacy P100 / TPU `v3-8`. Requires phone verification for GPU/internet (identity verification for TPU). Linking Colab Pro/Pro+ adds **+15 / +30 extra GPU hrs/wk** on Kaggle |
| **HF ZeroGPU (Free)** | Shared **RTX PRO 6000 Blackwell** (`large` = 48 GB slice @ 1× quota; `xlarge` = 96 GB @ 2× quota) | **5 min/day** free account (2 min unauth; **40 min/day** PRO, extensible at **$1 / 10 min**); resets 24 h after first use | Up to **2** free ZeroGPU Spaces (verified email, account >30 days) | **Gradio SDK only**; **no `torch.compile`** (use AOT compilation); built for demos, not long CLI sweeps |
| **Lightning AI (Free)** | **1 active CPU Studio** (16 GB) free 24/7 with **4 h restarts**; GPU Studios are pay-as-you-go | Free tier: **4 h** session limit on free CPU Studio and on A100/H100/H200 (unlimited T4/L4/L40S); max 2 concurrent GPUs; credits billed per second | **50 GB** persistent storage limit (**10 GB** free) | Pricing page (`lightning.ai/pricing`) currently lists **no** monthly free credits on Free (only Pro/Teams show 40/50 monthly); the academia docs page mentions 30 starter credits for verified students — verify current grant in your dashboard |
| **Modal (Starter)** | Serverless GPUs (**T4 → B300** + RTX PRO 6000) | **$0/mo + $30/mo included compute** (Functions & Sandboxes; **not** Model APIs as of Sep 1, 2026). Academic grants up to **$10k** | **1 TiB/mo** Volumes free (`$0.09/GiB/mo` beyond); **1 TiB/mo** egress | Default **60 s** keep-alive after last call is billed; CPU & RAM billed separately on top of GPU rate; `3×` for non-preemptible |
| **Paperspace Gradient (Free)** | Free CPU (`C4`) & **Free GPU (`M4000`, 8 GB)** subject to capacity | **6-hour** max auto-shutdown timeout on free-tier instances | **5 GB** included storage (`$0.29/GB/mo` extra) | `M4000` is Maxwell (no Tensor Cores, no BF16, unsupported by Triton); paid plans (**Pro $8/mo**, **Growth $39/mo**) unlock higher tiers |

### 1.3 Low-Cost Burst GPU On-Demand Pricing Snapshot (Dec 2026)

Rates below are verified directly from [Modal Pricing](https://modal.com/pricing) (per-second converted × 3600) and [RunPod Pricing](https://www.runpod.io/pricing) (Pods, updated Dec 15, 2026), plus [Lightning AI Pricing](https://lightning.ai/pricing) where listed. **Spot/interruptible pricing floats dynamically** — check the live console before launching (RunPod and Lightning offer interruptible/spot tiers at varying discounts; Modal Functions are preemptible by default, with `3×` cost for non-preemptible).

| GPU | VRAM / CC | Modal (base, +CPU/RAM) | RunPod Pods | Lightning AI (1× GPU) | Best Use for `inference-frontier-2026` |
|---|---|---|---|---|---|
| **T4** | 16 GB / `sm_75` | `$0.54/hr` (`$0.000150/s`) | — | `$0.55/hr` | Free on Colab/Kaggle; eager PyTorch parity only |
| **L4** | 24 GB / `sm_89` | `$0.74/hr` (`$0.000206/s`) | `$0.69/hr` | `$0.79/hr` | Cheapest **native FP8** check (`PROPOSALS.md #5`) + Triton |
| **L40S** | 48 GB / `sm_89` | `$1.99/hr` (`$0.000553/s`) | `$1.09/hr` | `$3.54/hr` | High-VRAM **native FP8** + DFlash2/MLA sweeps |
| **A100 80 GB** | 80 GB / `sm_80` | `$2.69/hr` (`$0.000747/s`) | `$2.09/hr` PCIe / `$2.19/hr` SXM | — | High-BW HBM2e BF16 baseline (no FP8/FP4) |
| **RTX PRO 6000 Blackwell** | 96 GB / `sm_120` | `$3.39/hr` (`$0.000942/s`) | `$2.69/hr` (`MIG 48GB`: `$1.39/hr`) | `$4.64/hr` | **Cheapest native FP4 (`NVFP4`)** + 96 GB GDDR7 (`~8.8 hr` fits in Modal `$30/mo` Starter credit minus CPU/RAM!) |
| **H100** | 80 GB / `sm_90` | `$4.29/hr` SXM5 (`$0.001192/s`) | `$2.89/hr` PCIe / `$4.39/hr` SXM (`NVL 94GB`: `$3.19/hr`) | `$5.82/hr` (8× rate/GPU) | Production **FP8** FlashMLA / vLLM / SGLang baselines |
| **H200 SXM** | 141 GB / `sm_90` | `$4.99/hr` (`$0.001386/s`) | `$5.29/hr` | `$4.50/hr` | Long-context 128K FP8 KV + larger MoE resident slots |
| **B200** | 180 GB / `sm_100` | `$7.49/hr` (`$0.002081/s`) | `$8.99/hr` | `$9.86/hr` (8× rate/GPU) | Full **datacenter Blackwell `sm_100`** native NVFP4/MXFP4 Tensor Cores + TE FP4 training |

*(Modal bills CPU at `$0.0000131/core/sec` ≈ `$0.047/core-hr` and RAM at `$0.00000222/GiB/sec` ≈ `$0.008/GiB-hr` on top of GPU seconds.)*

---

## 2. Module & Proposal → Hardware Mapping

| Repo Item | Key Symbols / Files | Local **RTX A6000** (`sm_86`, 48 GB) | Free **T4** (`sm_75`, 16 GB) | **L4 / L40S** (`sm_89`) | **H100 / H200** (`sm_90`) | **Blackwell** (`sm_120` / `sm_100`) | **TPU `v5e` / `v6e`** |
|---|---|---|---|---|---|---|---|
| [`nvfp4.py`](../src/inference_frontier/nvfp4.py) | `MXFP4Tensor`, `NVFP4Tensor`, `MixFP4Tensor`, `compare_fp4_formats` | Exact codebook/SQNR parity on GPU (`fp32`/`bf16`); **no native FP4/FP8 TC** | Numerical parity only (no BF16 TC, no FP8/FP4) | Native FP8 scale/activation experiments; no FP4 TC | Native FP8 comparisons; no FP4 TC | **Native `E2M1` FP4 TC** target (`sm_100` for TE FP4 train; `sm_100`/`sm_120` for inference) | XLA/JAX parity check in `fp32`/`bf16` only — **no native FP4 or 2× FP8** on `v5e` |
| **Proposal #1:** Triton E2M1 Dequant + GEMV | [`PROPOSALS.md`](../PROPOSALS.md) → `nvfp4.py` | **Primary dev target.** Official Triton `CC 8.0+`, 768 GB/s GDDR6 lets you measure packed 4.5 bpe bandwidth vs FP16 | **Caution:** `sm_75` is below upstream Triton's `CC 8.0+` floor; use PyTorch eager fallback or verify kernel compiles without `tl.dot`/async copy | **Good:** Official Triton `CC 8.0+` + FP8 TC | Best FP8-vs-dequant-FP4 baseline | Best target for `tl.dot_scaled` / `nvfp4` native FP4 comparisons | Not applicable (Triton CUDA target); write **Pallas** kernel if testing TPU |
| [`dflash_spec.py`](../src/inference_frontier/dflash_spec.py) & **Proposal #4:** DFlash2 Online Alignment | `DFlashBlockDrafter`, `exact_speculative_verify`, `dflash_early_position_loss`, `simulate_dflash_vs_eagle` | **Best value.** 48 GB fits real 7B–32B Q4/BF16 target + small draft model tests end-to-end | Small draft-model smoke tests (`fp16`); tight VRAM for target+draft | Good for 7B–14B FP8 target + drafter | Ideal for 32B–70B FP8 spec-decode latency | Ideal for 70B FP4 spec-decode latency | Strong for **drafter training / loss-weighting sweeps** in BF16 (especially `v5e-8` 128 GiB aggregate) |
| [`moe_tiering.py`](../src/inference_frontier/moe_tiering.py) & **Proposal #3:** Trace Replay Loader | `TierConfig`, `simulate_moe_tiering`, `generate_zipf_moe_trace` | **Best.** CPU simulator + real **PCIe Gen 4 x16 / local NVMe** validation measurements | CPU-bound simulator; Kaggle `T4 x2` tests CPU/RAM staging only (shared cloud VM NVMe skews timings) | Simulator runs on CPU | Simulator runs on CPU; real multi-GPU EP testing | Same | CPU-bound host simulator; TPU unneeded unless running real MoE router traces |
| [`pd_scheduler.py`](../src/inference_frontier/pd_scheduler.py) & **Proposal #2:** Paged Block Table | `RadixPrefixCache`, `simulate_serving`, `generate_agent_workload` | **Primary dev target.** CPU simulator + single-node engine validation | CPU-only simulator; Kaggle `T4 x2` can test 2-worker toy P/D over PCIe | Same (toy 1-GPU) | **Best** for real `2P+2D` RDMA/NVLink disagg serving benchmarks (with `H100`/`H200` clusters) | Best for NVLink 5 `NVFP4` P/D serving | Simulator is pure Python/NumPy; TPU not relevant for RDMA P/D |
| [`mla_kv.py`](../src/inference_frontier/mla_kv.py) | `MLAAttention`, `apply_rope` | **Primary dev.** Verify absorbed vs decompressed parity in `fp32`/`bf16`/`fp16` | Parity check in `fp32`/`fp16` | Parity + Flash-style baseline | **Best** for FlashMLA-class Hopper kernel comparisons | Best for Blackwell MLA FP4/FP8 kernels | Good for **XLA/JAX matrix-absorption parity** & BF16 memory-footprint scaling on `v5e-8` |
| [`kv_eviction.py`](../src/inference_frontier/kv_eviction.py) | `evict_kv_cache`, `eval_eviction_recall` | **Primary dev.** Fast long-context needle tests up to 48 GB VRAM | Good for synthetic `seq_len` sweeps up to ~15 GiB | Good up to 24 GB | Ideal for 128K+ real-model recall evals | Ideal for 128K+ real-model recall evals | Good for BF16 XLA parity on synthetic recall sweeps |
| **Proposal #5:** FP8 KV-Cache vs MLA Benchmark | `mla_kv.py`, `benchmarks/run_all.py` | Numerics & storage bytes only (emulated `E4M3`/`E5M2` — **no native FP8 TC speed**) | Numerics & storage bytes only (`torch.float8_e4m3fn` math emulated) | **Cheapest native FP8 TC** speed check (`sm_89`) | Production **80–141 GB native FP8** 8K–128K KV sweep | Stacked MLA + FP8 / FP4 KV comparison | **Mismatch:** `v5e` has no 2× FP8 TC speedup; benchmark BF16/INT8 instead |
| [`hw_sim.py`](../src/inference_frontier/hw_sim.py) | `HARDWARE_PRESETS`, `REPO_PROFILES`, `estimate_roofline`, `simulate_top30_matrix` | Pure Python analytical roofline — run locally on CPU, **calibrate** against real A6000 measurements | No GPU needed | Calibrate `sm_89` FP8 efficiency factor | Calibrate H200 preset against real run | Calibrate GB200/B200 preset against real run | Calibrate optional TPU preset (add separately; don't overwrite published tables) |

---

## 3. Exact Copy-Paste Setup Commands

### 3.1 Local Workstation (Ubuntu Linux x86_64 + RTX A6000 48 GB)

1. **Check driver version first.** As of December 2026, **PyTorch 2.16.0** (released Dec 11, 2026) defaults to **CUDA 13.2** wheels (`cu132`), which require **NVIDIA Driver R595+** on Linux (CUDA 13.0 requires R580+). If your driver is older, install `cu128` or `cu126` instead.

```bash
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,ecc.mode.current --format=csv
```

2. **Install `uv` (optional, faster than `pip`) and clone the repo:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# Open a new shell or: export PATH="$HOME/.local/bin:$PATH"

git clone https://github.com/drmysore/inference-frontier-2026.git
cd inference-frontier-2026
```

3. **Create a venv and install PyTorch + project deps:**

```bash
# Option A: uv (recommended) — match --torch-backend to your driver!
uv venv --python 3.12
source .venv/bin/activate
# Default PyTorch 2.16.0 wheel (CUDA 13.2, needs Linux driver R595+):
uv pip install torch --index-url https://download.pytorch.org/whl/cu132
# Or if your driver is older than R595 (use cu128 or cu126):
# uv pip install torch --index-url https://download.pytorch.org/whl/cu128
# uv pip install torch --index-url https://download.pytorch.org/whl/cu126
uv pip install -e ".[dev]" triton

# Option B: standard pip
# python3 -m venv .venv && source .venv/bin/activate
# pip install --upgrade pip
# pip install torch --index-url https://download.pytorch.org/whl/cu132
# pip install -e ".[dev]" triton
```

4. **Verify PyTorch CUDA, compute capability, `bfloat16`/`fp8` hardware flags, and Triton:**

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU[0]: {p.name} | CC {p.major}.{p.minor} (sm_{p.major}{p.minor}) | VRAM {p.total_memory/1e9:.2f} GB")
    print("Native BF16 TC (CC >= 8.0):", p.major >= 8)
    print("Native FP8 TC  (CC >= 8.9):", (p.major, p.minor) >= (8, 9))
    print("Native FP4 TC  (CC >= 10.0):", p.major >= 10)
    print("Triton official floor (CC >= 8.0):", p.major >= 8)
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16 if p.major >= 8 else torch.float16)
    y = x @ x
    torch.cuda.synchronize()
    print("Matmul smoke OK:", y.dtype, tuple(y.shape))
try:
    import triton
    print("Triton:", triton.__version__)
except Exception as e:
    print("Triton unavailable:", repr(e))
PY
```

5. **Run the 66 unit tests & CPU reference benchmark (without clobbering `RESULTS.md`):**

> **Gotcha:** [`benchmarks/run_all.py`](../benchmarks/run_all.py) unconditionally writes `RESULTS.md` with a hardcoded `"CPU-only, 1 thread"` header. Back it up or restore it after running on another host so you don't pollute the baseline table.

```bash
pytest -v
cp RESULTS.md /tmp/RESULTS.cpu_baseline.md
PYTHONPATH=src python -m benchmarks.run_all > /tmp/run_all.stdout.txt
cp /tmp/RESULTS.cpu_baseline.md RESULTS.md
```

6. **Quick Triton kernel sanity check (RTX A6000 `sm_86`, L4 `sm_89`, H100 `sm_90`, Blackwell `sm_100`/`sm_120`):**

```bash
python - <<'PY'
import torch, triton, triton.language as tl

assert torch.cuda.is_available(), "CUDA required"
major, minor = torch.cuda.get_device_capability(0)
if major < 8:
    raise RuntimeError(f"CC {major}.{minor} is below upstream Triton's CC 8.0+ supported floor.")

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

n = 1 << 20
x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
out = torch.empty_like(x)
add_kernel[((n + 1023) // 1024,)](x, y, out, n, BLOCK=1024)
torch.cuda.synchronize()
print("Triton smoke max err:", (out - (x + y)).abs().max().item())
PY
```

7. **Quick GPU module parity check (`nvfp4`, `mla_kv`, `kv_eviction`, `dflash_spec`):**

```bash
PYTHONPATH=src python - <<'PY'
import torch
from inference_frontier import (
    MLAAttention, compare_fp4_formats, quantize_nvfp4, dequantize_nvfp4,
    DFlashBlockDrafter, dflash_early_position_loss,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# 1. NVFP4 / MXFP4 / MixFP4 on GPU (math/SQNR parity; NOT native FP4 TC!)
x = torch.randn(2048, 2048, device=device)
q = quantize_nvfp4(x, block_size=16)
x_hat = dequantize_nvfp4(q)
rel_l2 = (x - x_hat).norm() / x.norm()
print(f"[{device}] NVFP4 rel_l2={rel_l2.item():.4f} bpe={q.bits_per_element}")

# 2. MLA absorbed vs decompressed parity on GPU
mla = MLAAttention(d_model=128, n_heads=8, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16).to(device)
xm = torch.randn(4, 64, 128, device=device)
with torch.no_grad():
    diff = (mla.forward_decompressed(xm) - mla.forward_absorbed(xm)).abs().max().item()
print(f"[{device}] MLA absorbed-vs-decompressed max_abs_diff={diff:.2e}")

# 3. DFlash drafter forward + weighted loss on GPU
drafter = DFlashBlockDrafter(vocab_size=256, d_model=64, block_size=8, num_layers=2, num_heads=4).to(device)
toks = torch.randint(0, 256, (4, 8), device=device)
hid = torch.randn(4, 32, 64, device=device)
loss = dflash_early_position_loss(drafter(toks, hid), toks)
loss.backward()
print(f"[{device}] DFlash loss={loss.item():.4f}")
PY
```

### 3.2 TPU Setup Check (Colab `v5e-1` / Kaggle `v5e-8`)

> **Important 2026 ecosystem change:** `pytorch/xla` (`torch_xla`) is **deprecated and archived as of November 15, 2026**, replaced by **TorchTPU** (`torch-tpu`, jointly built by Google and Meta). Colab's TPU runtime images already include `torch-tpu` (e.g., `0.2.0` noted in Colab release notes). Always check JAX first to confirm TPU topology, since Kaggle/Colab images pre-install JAX for `v5e`.

```python
# Run on a TPU runtime (Colab v5e-1 or Kaggle v5e-8)
import jax
print("JAX version:", jax.__version__)
print("JAX devices:", jax.devices())

try:
    import torch_tpu  # noqa: F401
    import torch
    print("TorchTPU available; PyTorch:", torch.__version__)
except Exception as e:
    print("TorchTPU not loaded (use JAX or check runtime image):", repr(e))
```

### 3.3 Modal Burst Script (Optional — Runs on `$30/mo` Starter Credit)

For a quick **native Blackwell `sm_120` RTX PRO 6000** or **L4 `sm_89` FP8** run without managing a VM:

```bash
pip install modal
modal setup
```

Save as a temporary script outside any fork (e.g. `~/scratch/modal_check.py`) and run `modal run ~/scratch/modal_check.py`:

```python
import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch", "numpy", "pytest", "triton")
    .run_commands("git clone https://github.com/drmysore/inference-frontier-2026.git /root/repo")
)
app = modal.App("inference-frontier-check")

@app.function(image=image, gpu="RTX-PRO-6000", timeout=600)  # or "L4", "H100", "B200"
def run_check():
    import subprocess, torch
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} CC {p.major}.{p.minor} VRAM {p.total_memory/1e9:.1f} GB")
    subprocess.run(["pytest", "-v"], cwd="/root/repo", check=True)

@app.local_entrypoint()
def main():
    run_check.remote()
```

*(Double-check the exact GPU string in Modal's current docs if `RTX-PRO-6000` is renamed or unavailable in your region.)*

---

## 4. Concrete Gotchas & Hard Limits

1. **Free Colab Anti-Abuse Bans (Enforced by Termination):**
   Per the [Colab FAQ](https://research.google.com/colaboratory/faq.html), free-tier runtimes (without a positive compute unit balance) **prohibit**: remote control (**SSH shells / remote desktops**), bypassing the notebook UI with a web UI, chess training, and running distributed computing workers. All managed Colab runtimes (free or paid) prohibit **remote proxies**, tunneling/web service hosting unrelated to interactive compute, crypto mining, and multi-account quota evasion. Do **not** install `cloudflared`, `ngrok`, or SSH tunnels in free Colab notebooks.
2. **Colab Idle Timeouts & Google Drive I/O Quotas:**
   Colab does **not** publish exact idle timeout minutes or daily GPU hour caps. Runtimes terminate when idle, max **12 hours** on free tier (**24 hours** continuous background execution on Pro+). Drive mounting (`drive.mount('/content/drive')`) times out or hits `OSError: [Errno 5] Input/output error` on folders with >~10,000 items or many small random reads — **tar/zip checkpoints**, write sequentially to a subfolder, and copy archives onto local VM disk (`/content/`) before reading.
3. **Kaggle P100 Retirement & Dual-T4 Memory Trap:**
   Kaggle retired the single Tesla P100 on **September 15, 2026** ([announcement](https://www.kaggle.com/discussions/product-announcements/735239)). Requests for P100 silently map to **`GPU T4 x2`**. Those are **two separate 16 GB cards (`~15 GiB` usable each), NOT one 32 GB VRAM pool** — single-GPU scripts leave GPU 1 idle unless using DDP / `device_map="auto"` / tensor parallelism.
4. **Kaggle Static Docs Lag & Verification Gates:**
   Official static pages (`kaggle.com/docs/notebooks`, `kaggle.com/docs/tpu`, `kaggle.com/docs/efficient-gpu-usage`) still contain legacy references to `P100` and `TPU v3-8`, even though the live accelerator menu exposes `GPU T4 x2` and `TPU v5e-8`. Stop interactive sessions explicitly (otherwise they burn weekly quota until the **60-minute idle timeout**). Don't use `Save & Run All` (Commit) solely to save work — it re-executes the entire notebook headlessly from top to bottom.
5. **Triton Compute Capability Floor (`sm_75` T4 Caveat):**
   Upstream [Triton README](https://github.com/triton-lang/triton/blob/main/README.md) specifies **Linux + NVIDIA Compute Capability `8.0+`** (Ampere+). Treat **RTX A6000 (`sm_86`)** and **L4 (`sm_89`)** as your real Triton dev targets; keep a pure-PyTorch eager fallback for T4 (`sm_75`) — especially for `tl.dot` / async-copy kernels.
6. **VRAM Ceilings & ECC on RTX A6000:**
   With ECC enabled (default), an RTX A6000 exposes slightly under 48 GiB usable (about ~45–46 GiB in `nvidia-smi`). Keep 70B 4-bit models tight (`~40 GB` weights leaves only a few GiB for KV cache unless MLA or FP8 KV is used). Never assume `nvfp4.py`'s unpacked FP32 tensor tests reflect real 4-bit VRAM usage — that's specifically what **Proposal #1** fixes (`uint8` nibble packing).
7. **PyTorch 2.16.0 Breaking Changes & Driver Compatibility:**
   PyTorch 2.16.0 (Dec 11, 2026) **removed** `torch.jit.script`, `torch.jit.trace`, `torch.jit.load`/`save`, and defaults to `cu132` (requires Linux driver **R595+**). Older host drivers must pick `cu128` or `cu126`.
8. **Blackwell `sm_120` vs `sm_100` Split:**
   Both `sm_100` (B200) and `sm_120` (RTX PRO 6000 Blackwell / RTX 5090) have native FP4 Tensor Cores for inference, **but** compiled cubins are not portable across `sm_120` ↔ `sm_100`/`sm_103`, and NVIDIA Transformer Engine FP4 *training* targets `sm_100`/`sm_103` only. Use CUDA `12.8+` (preferably `13.2+`) on any Blackwell GPU.
9. **TPU Precision Mismatch (`v5e` BF16 vs FP8 / `NVFP4`):**
   TPU `v5e` has **16 GiB HBM per chip** and **no native FP4** and **no 2× FP8 MXU throughput** (197 TFLOPs BF16 / 197 TFLOPs FP8 in GCP specs). Use TPUs for **BF16 XLA/JAX parity** (`mla_kv.py`, `dflash_spec.py` drafter training across `v5e-8`'s 128 GiB aggregate HBM), not FP8/NVFP4 throughput claims.
10. **Colab/Kaggle `benchmarks/run_all.py` Header Caveat:**
    `benchmarks/run_all.py` hardcodes `(..., CPU-only, 1 thread)` in the Markdown header it writes to `RESULTS.md` and calls `torch.set_num_threads(1)`. Always redirect stdout and avoid committing overwritten `RESULTS.md` when testing on GPUs/TPUs.
11. **Do Not Mix TensorFlow & PyTorch Carelessly on Old Colab Images:**
    Colab fixed a crash when importing TF before PyTorch CUDA in the **2026-12-07** runtime update, but pinning to the latest runtime image avoids regressions.

---

## 5. Ready-to-Run Colab / Kaggle Notebook Skeleton

Paste this into a single cell (or split by `# %%` markers) on **Google Colab** (T4 / L4 / A100 / G4 / `TPU v5e-1`) or **Kaggle Notebooks** (`GPU T4 x2` / `TPU v5e-8`). It auto-detects the runtime, preserves checkpoints safely, skips Triton on `sm_75` if unsupported, and runs the repo's tests + GPU checks without modifying `RESULTS.md`.

```python
# %% [1] Environment & Accelerator Detection
import os, pathlib, shutil, subprocess, sys

IS_KAGGLE = pathlib.Path("/kaggle/working").exists()
IS_COLAB = "COLAB_RELEASE_TAG" in os.environ or pathlib.Path("/content").exists() and not IS_KAGGLE

OUT_DIR = pathlib.Path("/kaggle/working/if2026_out") if IS_KAGGLE else pathlib.Path("/content/if2026_out")
WORK_DIR = pathlib.Path("/kaggle/working/inference-frontier-2026") if IS_KAGGLE else pathlib.Path("/content/inference-frontier-2026")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Platform: {'Kaggle' if IS_KAGGLE else 'Colab' if IS_COLAB else 'Local'} | Python: {sys.version.split()[0]}")

# Optional: persist results to Google Drive on Colab (avoid many small files!)
DRIVE_ARCHIVE_DIR = None
if IS_COLAB:
    USE_DRIVE = False  # Set True if you want checkpoints/results copied as a single tar.gz
    if USE_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_ARCHIVE_DIR = pathlib.Path("/content/drive/MyDrive/if2026_runs")
        DRIVE_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

import torch
HAS_CUDA = torch.cuda.is_available()
print("PyTorch:", torch.__version__, "| CUDA available:", HAS_CUDA)
CC = (0, 0)
if HAS_CUDA:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU[{i}]: {p.name} | sm_{p.major}{p.minor} | {p.total_memory / 1e9:.2f} GB")
    CC = torch.cuda.get_device_capability(0)
    print(f"  Capabilities -> BF16 TC: {CC >= (8,0)} | FP8 TC: {CC >= (8,9)} | FP4 TC: {CC >= (10,0)} | Triton CC>=8.0: {CC >= (8,0)}")
else:
    try:
        import jax
        print("JAX devices:", jax.devices())
    except Exception:
        print("No CUDA or JAX accelerator detected (CPU mode).")

# %% [2] Clone repo & install lightweight deps (do NOT overwrite prebuilt CUDA torch!)
if not WORK_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/drmysore/inference-frontier-2026.git", str(WORK_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(WORK_DIR), "pull", "--ff-only"], check=False)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest>=8.0"], check=True)

# %% [3] Run 66 unit tests + CPU benchmark suite (preserve RESULTS.md!)
results_md = WORK_DIR / "RESULTS.md"
backup_md = OUT_DIR / "RESULTS.orig.md"
shutil.copy2(results_md, backup_md)

subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=WORK_DIR, check=True)

env = dict(os.environ, PYTHONPATH=str(WORK_DIR / "src"))
bench_proc = subprocess.run([sys.executable, "-m", "benchmarks.run_all"], cwd=WORK_DIR, env=env, capture_output=True, text=True, check=True)
(OUT_DIR / "bench_stdout.md").write_text(bench_proc.stdout, encoding="utf-8")
shutil.copy2(backup_md, results_md)  # restore tracked file
print("Benchmarks saved to:", OUT_DIR / "bench_stdout.md")

# %% [4] Quick GPU Tensor / Parity / Bandwidth Smoke Check
if HAS_CUDA:
    import time
    sys.path.insert(0, str(WORK_DIR / "src"))
    from inference_frontier import MLAAttention, quantize_nvfp4, dequantize_nvfp4, DFlashBlockDrafter, dflash_early_position_loss

    device = "cuda:0"
    torch.manual_seed(0)

    # NVFP4 quantization parity (storage/math check, NOT native FP4 TC!)
    x = torch.randn(2048, 2048, device=device, dtype=torch.float32)
    q = quantize_nvfp4(x, block_size=16)
    x_hat = dequantize_nvfp4(q)
    rel_l2 = ((x - x_hat).norm() / x.norm()).item()

    # MLA absorption parity
    mla = MLAAttention(d_model=128, n_heads=8, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16).to(device)
    xm = torch.randn(4, 64, 128, device=device)
    with torch.no_grad():
        mla_diff = (mla.forward_decompressed(xm) - mla.forward_absorbed(xm)).abs().max().item()

    # DFlash parallel drafter forward + loss
    drafter = DFlashBlockDrafter(vocab_size=256, d_model=64, block_size=8, num_layers=2, num_heads=4).to(device)
    toks = torch.randint(0, 256, (4, 8), device=device)
    hid = torch.randn(4, 32, 64, device=device)
    dflash_loss = dflash_early_position_loss(drafter(toks, hid), toks).item()

    # Simple copy bandwidth check (sanity check against datasheet)
    a = torch.randn(64 * 1024 * 1024, device=device, dtype=torch.float32)  # 256 MiB
    b = torch.empty_like(a)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        b.copy_(a)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    bw_gbs = (2 * a.numel() * a.element_size() * iters) / dt / 1e9

    summary = (
        f"device={torch.cuda.get_device_name(0)} cc={CC}\n"
        f"nvfp4_rel_l2={rel_l2:.5f} bpe={q.bits_per_element}\n"
        f"mla_max_abs_diff={mla_diff:.2e}\n"
        f"dflash_loss={dflash_loss:.4f}\n"
        f"copy_bw_gbs={bw_gbs:.1f} GB/s\n"
    )
    print(summary)
    (OUT_DIR / "gpu_summary.txt").write_text(summary, encoding="utf-8")

    if CC >= (8, 0):
        try:
            import triton, triton.language as tl
            print("Triton ready:", triton.__version__)
        except Exception as e:
            print("Triton import note:", repr(e))
    else:
        print(f"Skipping Triton check on sm_{CC[0]}{CC[1]} (upstream floor is CC 8.0+).")

# %% [5] Archive single tar.gz (friendly to Drive I/O limits; Kaggle saves /kaggle/working automatically)
archive = shutil.make_archive(str(OUT_DIR.parent / "if2026_results"), "gztar", root_dir=OUT_DIR)
print("Archive written:", archive)
if DRIVE_ARCHIVE_DIR is not None:
    shutil.copy2(archive, DRIVE_ARCHIVE_DIR / pathlib.Path(archive).name)
    print("Copied archive to Google Drive:", DRIVE_ARCHIVE_DIR)
```

---

## 6. Sources & Verification Log

All URLs checked on **December 24, 2026**:

- **Google Colab**
  - FAQ (free tier limits, anti-abuse, SSH/proxy/web UI rules, Drive quotas, 12 h / 24 h limits): https://research.google.com/colaboratory/faq.html
  - Paid Pricing (`$9.99` / 100 CU, `$49.99` Pro+ 600 CU, 90-day expiry): https://colab.research.google.com/signup
  - Release Notes (2026-03-25 G4 RTX PRO 6000 Blackwell 96 GB; 2026-09-16 Python 3.13 / Ubuntu 24.04; 2026-12-07 TF+PyTorch fix; `torch-tpu 0.2.0`): https://colab.research.google.com/notebooks/relnotes.ipynb
  - TPU `v2-8` retirement → `v5e-1` announcement: https://github.com/googlecolab/colabtools/issues/5566
- **Kaggle**
  - Notebooks docs (12 h CPU/GPU, 9 h TPU, 20 GB `/kaggle/working`, Colab Pro/Pro+ +15/+30 h/wk): https://www.kaggle.com/docs/notebooks
  - Efficient GPU Usage Tips ("30 hours or sometimes higher" weekly quota, 60-min idle timeout): https://www.kaggle.com/docs/efficient-gpu-usage
  - TPUs docs (up to 20 h/wk, 9 h session): https://www.kaggle.com/docs/tpu
  - P100 retirement announcement (September 15, 2026): https://www.kaggle.com/discussions/product-announcements/735239
- **Other Free & Burst GPU Providers**
  - Hugging Face ZeroGPU (5 min/day free, RTX PRO 6000 Blackwell 48/96 GB, Gradio-only, no `torch.compile`): https://huggingface.co/docs/hub/spaces-zerogpu
  - Lightning AI Pricing (Free CPU Studio 4 h restarts, 50 GB limit / 10 GB free, per-second GPU/TPU rates): https://lightning.ai/pricing
  - Lightning AI Academia Docs (student credits note): https://lightning.ai/docs/platform/overview/setups/academia
  - Modal Pricing (`$30/mo` Starter credit, per-second B300/B200/H200/H100/RTX PRO 6000/A100/L40S/L4/T4 rates, CPU/RAM add-ons, `$10k` academic grants): https://modal.com/pricing
  - DigitalOcean Paperspace Pricing (Free GPU `M4000`, Pro/Growth plans, 5 GB storage): https://docs.digitalocean.com/products/paperspace/pricing/
  - DigitalOcean Paperspace Notebooks Features (6 h free-tier auto-shutdown): https://docs.digitalocean.com/products/paperspace/notebooks/details/features/
  - RunPod Pricing (Dec 15, 2026 Pods rates for B200, H200, RTX PRO 6000, H100, A100, L40S, L4): https://www.runpod.io/pricing
- **NVIDIA, Cloud TPU, PyTorch, Triton & `uv`**
  - RTX A6000 Datasheet (48 GB GDDR6 ECC, 384-bit, 768 GB/s, 300 W, NVLink 112.5 GB/s bi, 38.7 FP32 / 309.7 sparse Tensor): https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf
  - NVIDIA CUDA GPUs (Compute Capabilities): https://developer.nvidia.com/cuda/gpus
  - NVIDIA CUDA Binary Utilities 13.5 (`sm_75`..`sm_121`): https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html
  - NVIDIA CUDA Toolkit 13.5 Release Notes (driver branch table: CUDA 13.2 → R595, CUDA 13.0 → R580): https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
  - NVIDIA A100 Specs (80 GB HBM2e, 1,935/2,039 GB/s, 312 dense / 624 sparse BF16): https://www.nvidia.com/en-us/data-center/a100/
  - NVIDIA H100 Specs (80/94 GB, 3.35/3.9 TB/s, FP8/BF16 Tensor Cores): https://www.nvidia.com/en-us/data-center/h100/
  - NVIDIA L4 Specs (24 GB, 300 GB/s, 72 W, FP8/BF16 Tensor Cores; regional product page): https://www.nvidia.com/de-de/data-center/l4/
  - Cloud TPU `v5e` Docs (16 GiB HBM, 819 GB/s, 197 BF16 TFLOPs, 393 INT8 TOPs): https://docs.cloud.google.com/tpu/docs/v5e
  - Cloud TPU `v6e` Docs (32 GB / 31.25 GiB usable HBM, 1,638 GB/s, 918 BF16 TFLOPs): https://docs.cloud.google.com/tpu/docs/v6e
  - GCP TPU Machine Specs (explicitly lists `v5e` BF16 = 197, FP8 = 197 TFLOPs vs `TPU7x` 2× FP8): https://docs.cloud.google.com/compute/docs/tpus/tpu-machines
  - PyTorch Local Install Selector (`cu132` default): https://pytorch.org/get-started/locally/
  - PyTorch Releases (`v2.16.0`, Dec 11, 2026; TorchScript removal, `cu132` default, `cu135` / `cu128` / `cu126` options): https://github.com/pytorch/pytorch/releases
  - PyTorch/XLA deprecation notice (archived Nov 15, 2026 → TorchTPU): https://github.com/pytorch/xla
  - Introducing TorchTPU (Oct 20, 2026): https://pytorch.org/blog/introducing-torchtpu/
  - Triton README (Linux, NVIDIA CC `8.0+`): https://github.com/triton-lang/triton/blob/main/README.md
  - `uv` Installation Docs: https://docs.astral.sh/uv/getting-started/installation/
