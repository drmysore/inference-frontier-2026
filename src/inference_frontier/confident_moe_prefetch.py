"""Confidence- and entropy-gated MoE router-lookahead speculative prefetch.

Analytical discrete-event simulation (not hardware measurement) extending Wave-1
:mod:`inference_frontier.moe_prefetch` with:
- A PyTorch-calibrated lookahead-router logit model producing per-expert
  activation probabilities ``p_hat`` and normalized Shannon logit entropy
  ``H_norm = H(softmax(z / T)) / log(E)`` with zero oracle peeking at gate time.
- Configurable confidence (``tau_p``) and normalized-entropy (``tau_h``) gating
  (``"and"`` or ``"or"``), top-``m`` capping, and bus-idle gating.
- Eviction pinning protection for predicted resident and unconsumed prefetched
  experts, evaluated under both dedicated staging buffers and shared-pool
  staging (where premature eviction and cache pollution can occur).
- Miscalibration sensitivity analysis (scaling log-odds to model overconfident
  uncalibrated predictors).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import platform
from typing import Literal

import numpy as np
import torch

from inference_frontier.moe_prefetch import (
    BasePolicy,
    LookaheadConfig,
    MispredMode,
    PrefetchResult,
    TraceType,
    _BusQueue,
    _StagedEntry,
    _min_key_victim,
    aggregate_baseline_tiering,
    generate_multilayer_moe_trace,
    simulate_router_lookahead,
)
from inference_frontier.moe_tiering import TierConfig
from inference_frontier.traces import TraceRecord, generate_bursty_trace

GateMode = Literal["and", "or"]


@dataclass(frozen=True)
class RouterCalibrator:
    """Calibrated lookahead-router logit model fitted on a held-out split."""

    num_experts: int
    active_k: int
    target_p_hit: float
    snr_sigma: float
    mu_base: float
    w_logit: float
    w_entropy: float
    bias: float
    entropy_temperature: float
    cal_recall: float
    cal_ece: float
    cal_brier: float
    cal_seed: int


@dataclass(frozen=True)
class ConfidentLookaheadConfig:
    """Knobs for confidence- and entropy-gated MoE router-lookahead prefetch."""

    lookahead_depth: int = 1
    p_hit: float = 0.85
    tau_p: float = 0.0
    tau_h: float = 1.0
    gate_mode: GateMode = "and"
    max_prefetch_per_layer: int | None = None
    prefetch_nvme_to_gpu: bool = True
    bus_idle_only: bool = False
    pin_prefetched: bool = True
    separate_stage: bool = True
    max_pin_fraction: float = 0.5
    base_policy: BasePolicy = "lfu"
    mispred_mode: MispredMode = "uniform"
    snr_sigma: float = 0.35
    entropy_temperature: float = 1.0
    miscalibration_scale: float = 1.0
    cal_samples: int = 1200
    cal_seed: int = 42
    seed: int = 0

    def __post_init__(self) -> None:
        if self.lookahead_depth < 0:
            raise ValueError("lookahead_depth must be non-negative")
        if not (0.0 <= self.p_hit <= 1.0):
            raise ValueError("p_hit must be in [0.0, 1.0]")
        if not (0.0 <= self.tau_p <= 1.0):
            raise ValueError("tau_p must be in [0.0, 1.0]")
        if not (0.0 <= self.tau_h <= 1.0):
            raise ValueError("tau_h must be in [0.0, 1.0]")
        if self.gate_mode not in ("and", "or"):
            raise ValueError(f"Unsupported gate_mode {self.gate_mode!r}; expected 'and' or 'or'")
        if self.max_prefetch_per_layer is not None and self.max_prefetch_per_layer < 0:
            raise ValueError("max_prefetch_per_layer must be non-negative or None")
        if not (0.0 <= self.max_pin_fraction <= 1.0):
            raise ValueError("max_pin_fraction must be in [0.0, 1.0]")
        if self.base_policy not in ("lfu", "lru"):
            raise ValueError(f"Unsupported base_policy {self.base_policy!r}; expected 'lfu' or 'lru'")
        if self.mispred_mode not in ("uniform", "marginal"):
            raise ValueError(f"Unsupported mispred_mode {self.mispred_mode!r}; expected 'uniform' or 'marginal'")
        if self.snr_sigma < 0.0:
            raise ValueError("snr_sigma must be non-negative")
        if self.entropy_temperature <= 0.0:
            raise ValueError("entropy_temperature must be positive")
        if self.miscalibration_scale <= 0.0:
            raise ValueError("miscalibration_scale must be positive")
        if self.cal_samples < 16:
            raise ValueError("cal_samples must be >= 16")


@dataclass(frozen=True)
class ConfidentPrefetchResult:
    """Summary metrics for confidence- and entropy-gated MoE lookahead prefetch."""

    base: PrefetchResult
    tau_p: float
    tau_h: float
    gate_mode: GateMode
    bus_idle_only: bool
    pin_prefetched: bool
    separate_stage: bool
    miscalibration_scale: float
    candidates_evaluated: int = 0
    candidates_passed_gate: int = 0
    candidates_skipped_resident: int = 0
    candidates_skipped_bus_busy: int = 0
    pins_applied: int = 0
    pinned_evictions_prevented: int = 0
    pollution_evictions: int = 0
    prefetched_evicted_before_use: int = 0
    eval_ece: float = 0.0
    eval_brier: float = 0.0
    mean_pred_prob: float = 0.0
    mean_norm_entropy: float = 0.0
    cal_ece: float = 0.0
    notes: str = ""

    @property
    def policy(self) -> str:
        return self.base.policy

    @property
    def tokens_per_sec(self) -> float:
        return self.base.tokens_per_sec

    @property
    def gpu_hit_rate(self) -> float:
        return self.base.gpu_hit_rate

    @property
    def ram_hit_rate(self) -> float:
        return self.base.ram_hit_rate

    @property
    def nvme_miss_rate(self) -> float:
        return self.base.nvme_miss_rate

    @property
    def prefetch_accuracy(self) -> float:
        return self.base.prefetch_accuracy

    @property
    def wasted_bandwidth_gb(self) -> float:
        return self.base.wasted_bandwidth_gb

    @property
    def contention_stall_ms(self) -> float:
        return self.base.contention_stall_ms

    @property
    def gate_pass_rate(self) -> float:
        return (self.candidates_passed_gate / self.candidates_evaluated) if self.candidates_evaluated > 0 else 0.0


def compute_ece_and_brier(probs: np.ndarray, labels: np.ndarray, num_bins: int = 10) -> tuple[float, float]:
    """Compute equal-width Expected Calibration Error (ECE) and Brier score."""
    if probs.size == 0:
        return 0.0, 0.0
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.shape != y.shape:
        raise ValueError("probs and labels must have the same number of elements")
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")

    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = float(p.size)
    for b_idx in range(num_bins):
        lo = edges[b_idx]
        hi = edges[b_idx + 1]
        if b_idx == num_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return ece, brier


def _normalized_entropy(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    num_experts = logits.shape[-1]
    if num_experts <= 1:
        return torch.zeros(logits.shape[:-1], dtype=logits.dtype)
    probs = torch.softmax(logits / temperature, dim=-1)
    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    return ent / math.log(num_experts)


def _sample_logit_batch(
    num_steps: int,
    num_experts: int,
    active_k: int,
    mu_base: float,
    snr_sigma: float,
    seed: int,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((num_steps, num_experts)).astype(np.float32)
    if snr_sigma > 0.0:
        g = rng.standard_normal((num_steps, 1)).astype(np.float32)
        mult = np.exp(snr_sigma * g - 0.5 * (snr_sigma ** 2))
    else:
        mult = np.ones((num_steps, 1), dtype=np.float32)
    z[:, :active_k] += np.float32(mu_base) * mult
    return torch.from_numpy(z)


_CALIBRATOR_CACHE: dict[tuple[int, int, float, float, float, int, int], RouterCalibrator] = {}


def fit_router_calibrator(
    num_experts: int,
    active_k: int,
    target_p_hit: float,
    snr_sigma: float = 0.35,
    entropy_temperature: float = 1.0,
    cal_samples: int = 1200,
    cal_seed: int = 42,
) -> RouterCalibrator:
    """Fit a PyTorch logistic calibrator mapping ``(top-k logit, H_norm)`` to ``P(active)``.

    Step 1 finds ``mu_base`` via bisection so average top-``k`` recall equals
    ``target_p_hit`` under log-normal step-level SNR heterogeneity.
    Step 2 fits Platt-style weights ``(w_logit, w_entropy, bias)`` on ``cal_seed``
    via L-BFGS minimizing binary cross-entropy.
    Step 3 evaluates calibration ECE, Brier score, and recall on an independent
    validation split (``cal_seed + 1``).
    """
    torch.set_num_threads(1)
    if num_experts <= 0 or not (1 <= active_k <= num_experts):
        raise ValueError("invalid num_experts / active_k combination")
    if not (0.0 <= target_p_hit <= 1.0):
        raise ValueError("target_p_hit must be in [0.0, 1.0]")
    if snr_sigma < 0.0:
        raise ValueError("snr_sigma must be non-negative")
    if entropy_temperature <= 0.0:
        raise ValueError("entropy_temperature must be positive")
    if cal_samples < 16:
        raise ValueError("cal_samples must be >= 16")

    key = (
        num_experts,
        active_k,
        round(target_p_hit, 6),
        round(snr_sigma, 6),
        round(entropy_temperature, 6),
        cal_samples,
        cal_seed,
    )
    cached = _CALIBRATOR_CACHE.get(key)
    if cached is not None:
        return cached

    if active_k == num_experts or target_p_hit >= 1.0:
        mu_base = 20.0
    elif target_p_hit <= 0.0:
        mu_base = 0.0
    else:
        # Use fixed common random draws during bisection for monotonic convergence.
        r_bis = np.random.default_rng(cal_seed + 100_003)
        n_bis = min(max(cal_samples, 400), 1200)
        base_noise = r_bis.standard_normal((n_bis, num_experts)).astype(np.float32)
        if snr_sigma > 0.0:
            g_bis = r_bis.standard_normal((n_bis, 1)).astype(np.float32)
            mult_bis = np.exp(snr_sigma * g_bis - 0.5 * (snr_sigma ** 2)).astype(np.float32)
        else:
            mult_bis = np.ones((n_bis, 1), dtype=np.float32)

        def _eval_recall(mu_val: float) -> float:
            z = base_noise.copy()
            z[:, :active_k] += np.float32(mu_val) * mult_bis
            if active_k == num_experts:
                return 1.0
            topk = np.argpartition(-z, active_k, axis=1)[:, :active_k]
            return float((topk < active_k).mean())

        lo, hi = 0.0, 14.0
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            if _eval_recall(mid) < target_p_hit:
                lo = mid
            else:
                hi = mid
        mu_base = 0.5 * (lo + hi)

    z_cal = _sample_logit_batch(cal_samples, num_experts, active_k, mu_base, snr_sigma, seed=cal_seed)
    z_topk_cal, idx_topk_cal = torch.topk(z_cal, active_k, dim=1)
    y_topk_cal = (idx_topk_cal < active_k).float()
    h_cal = _normalized_entropy(z_cal, entropy_temperature).unsqueeze(1).expand(-1, active_k)

    y_mean = float(y_topk_cal.mean().item())
    if y_mean <= 1e-6 or y_mean >= 1.0 - 1e-6:
        w_logit = 0.0
        w_entropy = 0.0
        bias = 12.0 if y_mean >= 0.5 else -12.0
    else:
        feat_cal = torch.stack([z_topk_cal.reshape(-1), h_cal.reshape(-1)], dim=1)
        y_flat = y_topk_cal.reshape(-1)
        w = torch.zeros(2, dtype=torch.float32, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.LBFGS([w, b], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            # Mild L2 penalty keeps logistic weights finite on near-separable oracle regimes.
            loss = torch.nn.functional.binary_cross_entropy_with_logits(feat_cal @ w + b, y_flat) + 1e-4 * (w ** 2).sum()
            loss.backward()
            return loss

        optimizer.step(_closure)
        w_logit = float(w.detach()[0].item())
        w_entropy = float(w.detach()[1].item())
        bias = float(b.detach()[0].item())

    # Evaluate calibration strictly out-of-sample on cal_seed + 1.
    z_val = _sample_logit_batch(cal_samples, num_experts, active_k, mu_base, snr_sigma, seed=cal_seed + 1)
    z_topk_val, idx_topk_val = torch.topk(z_val, active_k, dim=1)
    y_topk_val = (idx_topk_val < active_k).float()
    h_val = _normalized_entropy(z_val, entropy_temperature).unsqueeze(1).expand(-1, active_k)
    with torch.no_grad():
        logits_val = w_logit * z_topk_val + w_entropy * h_val + bias
        probs_val = torch.sigmoid(logits_val)
    cal_recall = float(y_topk_val.mean().item())
    cal_ece, cal_brier = compute_ece_and_brier(probs_val.numpy(), y_topk_val.numpy())

    cal = RouterCalibrator(
        num_experts=num_experts,
        active_k=active_k,
        target_p_hit=target_p_hit,
        snr_sigma=snr_sigma,
        mu_base=mu_base,
        w_logit=w_logit,
        w_entropy=w_entropy,
        bias=bias,
        entropy_temperature=entropy_temperature,
        cal_recall=cal_recall,
        cal_ece=cal_ece,
        cal_brier=cal_brier,
        cal_seed=cal_seed,
    )
    _CALIBRATOR_CACHE[key] = cal
    return cal


def records_to_multilayer_trace(records: Sequence[TraceRecord]) -> list[list[list[int]]]:
    """Adapt single-layer ``traces.TraceRecord`` streams into ``trace[token][layer=0]``."""
    if not records:
        return []
    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    flat_steps: list[list[int]] = []
    missing_indices: list[int] = []
    for idx, rec in enumerate(ordered):
        if not isinstance(rec, TraceRecord):
            raise TypeError(f"records[{idx}] must be a TraceRecord, got {type(rec).__name__}")
        if rec.expert_ids is None:
            missing_indices.append(idx)
            continue
        flat_steps.extend(rec.expert_ids)
    if missing_indices:
        raise ValueError(
            f"{len(missing_indices)} trace record(s) missing expert_ids (first missing index: {missing_indices[0]})"
        )
    return [[step] for step in flat_steps]


@dataclass
class _SharedPrefetch:
    target_step: int
    target_layer: int
    expert_id: int
    target_tier: Literal["gpu", "ram"]
    ready_at_ms: float
    pcie_bytes: int
    nvme_bytes: int


def _lru_pop_victim(od: OrderedDict[int, None], pinned: set[int]) -> tuple[int, bool]:
    """Evict the least-recently-used key, skipping pinned entries when possible."""
    skipped_pinned = False
    for eid in od:
        if eid in pinned:
            skipped_pinned = True
            continue
        od.pop(eid)
        return eid, skipped_pinned
    # Fallback if every resident slot is pinned: never violate capacity invariants.
    eid, _ = od.popitem(last=False)
    return eid, False


def _passes_gate(prob: float, norm_entropy: float, tau_p: float, tau_h: float, gate_mode: GateMode) -> bool:
    prob_ok = prob >= tau_p
    ent_ok = norm_entropy <= tau_h
    return (prob_ok and ent_ok) if gate_mode == "and" else (prob_ok or ent_ok)


def simulate_confident_lookahead(
    trace: Sequence[Sequence[Sequence[int]]],
    config: TierConfig | None = None,
    lookahead: ConfidentLookaheadConfig | None = None,
    calibrator: RouterCalibrator | None = None,
) -> ConfidentPrefetchResult:
    """Simulate 3-tier MoE offloading with confidence/entropy-gated lookahead and pinning.

    When ``lookahead.lookahead_depth == 0``, behavior matches
    :func:`inference_frontier.moe_prefetch.simulate_router_lookahead` and
    :func:`inference_frontier.moe_prefetch.aggregate_baseline_tiering` exactly.
    """
    torch.set_num_threads(1)
    cfg = config if config is not None else TierConfig()
    lh = lookahead if lookahead is not None else ConfidentLookaheadConfig()

    num_tokens = len(trace)
    if num_tokens == 0:
        empty_base = PrefetchResult(
            policy="confident_lookahead",
            num_tokens=0,
            num_layers=0,
            total_lookups=0,
            gpu_hits=0,
            ram_hits=0,
            nvme_misses=0,
            gpu_hit_rate=0.0,
            ram_hit_rate=0.0,
            nvme_miss_rate=0.0,
            fast_tier_hit_rate=0.0,
            pcie_bytes=0,
            nvme_bytes=0,
            mean_step_latency_ms=0.0,
            p95_step_latency_ms=0.0,
            total_latency_ms=0.0,
            tokens_per_sec=0.0,
            max_gpu_occupancy=0,
            max_ram_occupancy=0,
            lookahead_depth=lh.lookahead_depth,
            p_hit=lh.p_hit,
            base_policy=lh.base_policy,
        )
        return ConfidentPrefetchResult(
            base=empty_base,
            tau_p=lh.tau_p,
            tau_h=lh.tau_h,
            gate_mode=lh.gate_mode,
            bus_idle_only=lh.bus_idle_only,
            pin_prefetched=lh.pin_prefetched,
            separate_stage=lh.separate_stage,
            miscalibration_scale=lh.miscalibration_scale,
        )

    num_layers = len(trace[0])
    if num_layers == 0:
        raise ValueError("trace must contain at least one layer")
    total_steps = num_tokens * num_layers

    for t_idx in range(num_tokens):
        if len(trace[t_idx]) != num_layers:
            raise ValueError(f"token {t_idx} has {len(trace[t_idx])} layers; expected {num_layers}")
        for l_idx in range(num_layers):
            for eid in trace[t_idx][l_idx]:
                if not (0 <= int(eid) < cfg.num_experts):
                    raise ValueError(f"expert id {eid} out of range [0, {cfg.num_experts})")

    rng = np.random.default_rng(lh.seed)
    expert_bytes = cfg.expert_size_bytes
    hbm_ms = cfg.hbm_transfer_ms
    pcie_ms = cfg.pcie_transfer_ms
    nvme_ms = cfg.nvme_transfer_ms
    prefetch_cap = cfg.active_k if lh.max_prefetch_per_layer is None else lh.max_prefetch_per_layer
    max_gpu_pins = int(math.floor(cfg.gpu_slots * lh.max_pin_fraction)) if lh.pin_prefetched else 0
    max_ram_pins = int(math.floor(cfg.ram_slots * lh.max_pin_fraction)) if lh.pin_prefetched else 0

    cal: RouterCalibrator | None = None
    if lh.lookahead_depth > 0:
        if calibrator is not None:
            if calibrator.num_experts != cfg.num_experts or calibrator.active_k != cfg.active_k:
                raise ValueError("calibrator num_experts/active_k must match TierConfig")
            cal = calibrator
        else:
            cal = fit_router_calibrator(
                num_experts=cfg.num_experts,
                active_k=cfg.active_k,
                target_p_hit=lh.p_hit,
                snr_sigma=lh.snr_sigma,
                entropy_temperature=lh.entropy_temperature,
                cal_samples=lh.cal_samples,
                cal_seed=lh.cal_seed,
            )

    # Vectorize noisy lookahead logit generation once per run for fast CPU sweeps.
    pred_probs_all: np.ndarray | None = None
    pred_is_true_all: np.ndarray | None = None
    pred_entropy_all: np.ndarray | None = None
    if cal is not None and total_steps > lh.lookahead_depth:
        n_pred_steps = total_steps - lh.lookahead_depth
        z_eval = _sample_logit_batch(
            num_steps=n_pred_steps,
            num_experts=cfg.num_experts,
            active_k=cfg.active_k,
            mu_base=cal.mu_base,
            snr_sigma=cal.snr_sigma,
            seed=lh.seed + 7919,
        )
        h_eval = _normalized_entropy(z_eval, cal.entropy_temperature)
        z_topk, idx_topk = torch.topk(z_eval, cfg.active_k, dim=1)
        raw_logits = cal.w_logit * z_topk + cal.w_entropy * h_eval.unsqueeze(1) + cal.bias
        probs_topk = torch.sigmoid(raw_logits * lh.miscalibration_scale)
        pred_probs_all = probs_topk.numpy().astype(np.float64)
        pred_is_true_all = (idx_topk < cfg.active_k).numpy()
        pred_entropy_all = h_eval.numpy().astype(np.float64)

    marginal_cdfs: list[np.ndarray] | None = None
    if lh.mispred_mode == "marginal" and lh.lookahead_depth > 0:
        marginal_cdfs = []
        for l_idx in range(num_layers):
            counts = np.ones(cfg.num_experts, dtype=np.float64)
            for t_idx in range(num_tokens):
                for eid in trace[t_idx][l_idx]:
                    counts[int(eid)] += 1.0
            probs = counts / counts.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            marginal_cdfs.append(cdf)

    gpu_lru: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(num_layers)]
    ram_lru: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(num_layers)]
    gpu_set: list[set[int]] = [set() for _ in range(num_layers)]
    ram_set: list[set[int]] = [set() for _ in range(num_layers)]
    freq = np.zeros((num_layers, cfg.num_experts), dtype=np.int64)
    last_used = np.full((num_layers, cfg.num_experts), -1, dtype=np.int64)

    # Pin expiry maps store expert_id -> target_step (protected until target_step finishes).
    pin_gpu: list[dict[int, int]] = [{} for _ in range(num_layers)]
    pin_ram: list[dict[int, int]] = [{} for _ in range(num_layers)]

    # Dedicated staging buffer (separate_stage=True) vs shared-pool tracking (separate_stage=False).
    staged_by_step: dict[int, dict[int, _StagedEntry]] = {}
    shared_inflight: list[_SharedPrefetch] = []
    shared_unconsumed: dict[tuple[int, int], _SharedPrefetch] = {}

    sim_time_ms = 0.0
    nvme_bus = _BusQueue()
    pcie_bus = _BusQueue()

    gpu_hits = 0
    ram_hits = 0
    nvme_misses = 0
    pcie_bytes = 0
    nvme_bytes = 0
    max_gpu_occ = 0
    max_ram_occ = 0

    router_predictions = 0
    router_correct = 0
    prefetch_issued = 0
    prefetch_hits = 0
    prefetch_wasted = 0
    prefetch_full_hits = 0
    prefetch_partial_hits = 0
    prefetch_pcie_bytes = 0
    prefetch_nvme_bytes = 0
    wasted_pcie_bytes = 0
    wasted_nvme_bytes = 0
    contention_stall_ms = 0.0

    candidates_evaluated = 0
    candidates_passed_gate = 0
    candidates_skipped_resident = 0
    candidates_skipped_bus_busy = 0
    pins_applied = 0
    pinned_evictions_prevented = 0
    pollution_evictions = 0
    prefetched_evicted_before_use = 0

    eval_probs_list: list[np.ndarray] = []
    eval_labels_list: list[np.ndarray] = []
    entropy_sum = 0.0
    entropy_count = 0

    step_latencies: list[float] = []

    def _active_pins_gpu(l_idx: int, step_now: int) -> set[int]:
        if not lh.pin_prefetched:
            return set()
        return {eid for eid, exp in pin_gpu[l_idx].items() if exp >= step_now}

    def _active_pins_ram(l_idx: int, step_now: int) -> set[int]:
        if not lh.pin_prefetched:
            return set()
        return {eid for eid, exp in pin_ram[l_idx].items() if exp >= step_now}

    def _prune_pins(l_idx: int, before_step: int) -> None:
        if pin_gpu[l_idx]:
            pin_gpu[l_idx] = {e: exp for e, exp in pin_gpu[l_idx].items() if exp >= before_step}
        if pin_ram[l_idx]:
            pin_ram[l_idx] = {e: exp for e, exp in pin_ram[l_idx].items() if exp >= before_step}

    def _handle_shared_eviction(l_idx: int, victim: int, by_speculative: bool) -> None:
        nonlocal prefetch_wasted, wasted_pcie_bytes, wasted_nvme_bytes
        nonlocal prefetched_evicted_before_use, pollution_evictions
        if lh.separate_stage:
            return
        entry = shared_unconsumed.pop((l_idx, victim), None)
        if entry is not None:
            prefetched_evicted_before_use += 1
            prefetch_wasted += 1
            wasted_pcie_bytes += entry.pcie_bytes
            wasted_nvme_bytes += entry.nvme_bytes
            pin_gpu[l_idx].pop(victim, None)
            pin_ram[l_idx].pop(victim, None)
        elif by_speculative:
            pollution_evictions += 1

    def _select_lfu_victim(
        l_idx: int,
        tier: set[int],
        score_fn,
        exclude: set[int],
        pinned: set[int],
    ) -> int | None:
        nonlocal pinned_evictions_prevented
        raw_victim = _min_key_victim(tier, score_fn, exclude=exclude)
        if raw_victim is None:
            return None
        if not pinned or raw_victim not in pinned:
            return raw_victim
        pin_victim = _min_key_victim(tier, score_fn, exclude=exclude | pinned)
        if pin_victim is not None:
            pinned_evictions_prevented += 1
            return pin_victim
        return raw_victim

    def _admit_lfu(
        l_idx: int,
        eid: int,
        was_ram: bool,
        step_active: set[int],
        step_now: int,
        by_speculative: bool = False,
    ) -> bool:
        g = gpu_set[l_idx]
        r = ram_set[l_idx]
        if eid in g:
            return False
        pinned_g = _active_pins_gpu(l_idx, step_now)
        pinned_r = _active_pins_ram(l_idx, step_now)

        def _score(x: int) -> tuple[int, int]:
            return (int(freq[l_idx, x]), int(last_used[l_idx, x]))

        incoming_key = _score(eid)
        if cfg.gpu_slots > 0:
            if len(g) < cfg.gpu_slots:
                if was_ram:
                    r.discard(eid)
                g.add(eid)
                return True
            gpu_victim = _select_lfu_victim(l_idx, g, _score, exclude=step_active, pinned=pinned_g)
            if gpu_victim is not None and (by_speculative or incoming_key >= _score(gpu_victim)):
                g.remove(gpu_victim)
                _handle_shared_eviction(l_idx, gpu_victim, by_speculative=by_speculative)
                g.add(eid)
                if was_ram:
                    r.discard(eid)
                    if cfg.ram_slots > 0:
                        r.add(gpu_victim)
                elif cfg.ram_slots > 0:
                    if len(r) < cfg.ram_slots:
                        r.add(gpu_victim)
                    else:
                        ram_victim = _select_lfu_victim(l_idx, r, _score, exclude=step_active, pinned=pinned_r)
                        if ram_victim is not None and _score(gpu_victim) >= _score(ram_victim):
                            r.remove(ram_victim)
                            _handle_shared_eviction(l_idx, ram_victim, by_speculative=by_speculative)
                            r.add(gpu_victim)
                return True

        if not was_ram and cfg.ram_slots > 0:
            if len(r) < cfg.ram_slots:
                r.add(eid)
                return True
            ram_victim = _select_lfu_victim(l_idx, r, _score, exclude=step_active, pinned=pinned_r)
            if ram_victim is not None and (by_speculative or incoming_key >= _score(ram_victim)):
                r.remove(ram_victim)
                _handle_shared_eviction(l_idx, ram_victim, by_speculative=by_speculative)
                r.add(eid)
                return True
        return False

    def _admit_lru(
        l_idx: int,
        eid: int,
        step_now: int,
        by_speculative: bool = False,
    ) -> None:
        nonlocal pinned_evictions_prevented
        g = gpu_lru[l_idx]
        r = ram_lru[l_idx]
        if eid in g:
            return
        pinned_g = _active_pins_gpu(l_idx, step_now)
        pinned_r = _active_pins_ram(l_idx, step_now)
        was_ram = eid in r
        if was_ram:
            r.pop(eid)
        if cfg.gpu_slots > 0:
            if len(g) >= cfg.gpu_slots:
                evicted_gpu, skipped_g = _lru_pop_victim(g, pinned_g)
                if skipped_g:
                    pinned_evictions_prevented += 1
                _handle_shared_eviction(l_idx, evicted_gpu, by_speculative=by_speculative)
                if cfg.ram_slots > 0:
                    if len(r) >= cfg.ram_slots:
                        evicted_ram, skipped_r = _lru_pop_victim(r, pinned_r)
                        if skipped_r:
                            pinned_evictions_prevented += 1
                        _handle_shared_eviction(l_idx, evicted_ram, by_speculative=by_speculative)
                    r[evicted_gpu] = None
            g[eid] = None
        elif cfg.ram_slots > 0 and not was_ram:
            if len(r) >= cfg.ram_slots:
                evicted_ram, skipped_r = _lru_pop_victim(r, pinned_r)
                if skipped_r:
                    pinned_evictions_prevented += 1
                _handle_shared_eviction(l_idx, evicted_ram, by_speculative=by_speculative)
            r[eid] = None

    def _materialize_shared(now_ms: float, step_now: int) -> None:
        nonlocal prefetch_wasted, wasted_pcie_bytes, wasted_nvme_bytes, pins_applied
        nonlocal max_gpu_occ, max_ram_occ
        if not shared_inflight:
            return
        still_inflight: list[_SharedPrefetch] = []
        for entry in shared_inflight:
            if entry.ready_at_ms > now_ms or entry.target_step < step_now:
                still_inflight.append(entry)
                continue
            tl = entry.target_layer
            eid = entry.expert_id
            in_g = (eid in gpu_lru[tl]) if lh.base_policy == "lru" else (eid in gpu_set[tl])
            in_r = (eid in ram_lru[tl]) if lh.base_policy == "lru" else (eid in ram_set[tl])
            if in_g:
                prefetch_wasted += 1
                wasted_pcie_bytes += entry.pcie_bytes
                wasted_nvme_bytes += entry.nvme_bytes
                continue
            if entry.target_tier == "gpu" and cfg.gpu_slots > 0:
                if lh.base_policy == "lru":
                    _admit_lru(tl, eid, step_now=step_now, by_speculative=True)
                    occ_g, occ_r = len(gpu_lru[tl]), len(ram_lru[tl])
                else:
                    admitted = _admit_lfu(tl, eid, was_ram=in_r, step_active=set(), step_now=step_now, by_speculative=True)
                    if not admitted:
                        prefetch_wasted += 1
                        wasted_pcie_bytes += entry.pcie_bytes
                        wasted_nvme_bytes += entry.nvme_bytes
                        continue
                    occ_g, occ_r = len(gpu_set[tl]), len(ram_set[tl])
                shared_unconsumed[(tl, eid)] = entry
                if lh.pin_prefetched and max_gpu_pins > 0:
                    if eid in pin_gpu[tl]:
                        pin_gpu[tl][eid] = max(pin_gpu[tl][eid], entry.target_step)
                    else:
                        if len(pin_gpu[tl]) >= max_gpu_pins:
                            displace = next((k for k in pin_gpu[tl] if (tl, k) not in shared_unconsumed), None)
                            if displace is not None:
                                pin_gpu[tl].pop(displace)
                        if len(pin_gpu[tl]) < max_gpu_pins:
                            pin_gpu[tl][eid] = entry.target_step
                            pins_applied += 1
            elif entry.target_tier == "ram" and cfg.ram_slots > 0:
                if in_r:
                    prefetch_wasted += 1
                    wasted_pcie_bytes += entry.pcie_bytes
                    wasted_nvme_bytes += entry.nvme_bytes
                    continue
                if lh.base_policy == "lru":
                    r = ram_lru[tl]
                    if len(r) >= cfg.ram_slots:
                        evicted_ram, skipped_r = _lru_pop_victim(r, _active_pins_ram(tl, step_now))
                        if skipped_r:
                            pinned_evictions_prevented += 1
                        _handle_shared_eviction(tl, evicted_ram, by_speculative=True)
                    r[eid] = None
                    occ_g, occ_r = len(gpu_lru[tl]), len(ram_lru[tl])
                else:
                    admitted = _admit_lfu(tl, eid, was_ram=False, step_active=set(), step_now=step_now, by_speculative=True)
                    if not admitted:
                        prefetch_wasted += 1
                        wasted_pcie_bytes += entry.pcie_bytes
                        wasted_nvme_bytes += entry.nvme_bytes
                        continue
                    occ_g, occ_r = len(gpu_set[tl]), len(ram_set[tl])
                shared_unconsumed[(tl, eid)] = entry
                if lh.pin_prefetched and max_ram_pins > 0:
                    if eid in pin_ram[tl]:
                        pin_ram[tl][eid] = max(pin_ram[tl][eid], entry.target_step)
                    else:
                        if len(pin_ram[tl]) >= max_ram_pins:
                            displace = next((k for k in pin_ram[tl] if (tl, k) not in shared_unconsumed), None)
                            if displace is not None:
                                pin_ram[tl].pop(displace)
                        if len(pin_ram[tl]) < max_ram_pins:
                            pin_ram[tl][eid] = entry.target_step
                            pins_applied += 1
            else:
                prefetch_wasted += 1
                wasted_pcie_bytes += entry.pcie_bytes
                wasted_nvme_bytes += entry.nvme_bytes
                continue
            if occ_g > max_gpu_occ:
                max_gpu_occ = occ_g
            if occ_r > max_ram_occ:
                max_ram_occ = occ_r
        shared_inflight[:] = still_inflight

    def _map_predictions(
        step_idx: int,
        target_layer: int,
        true_experts: list[int],
    ) -> list[tuple[int, float, float]]:
        nonlocal router_predictions, router_correct, entropy_sum, entropy_count
        assert pred_probs_all is not None and pred_is_true_all is not None and pred_entropy_all is not None
        probs_row = pred_probs_all[step_idx]
        is_true_row = pred_is_true_all[step_idx]
        norm_ent = float(pred_entropy_all[step_idx])
        entropy_sum += norm_ent
        entropy_count += 1

        k_eff = min(len(true_experts), len(probs_row))
        probs_use = probs_row[:k_eff]
        true_flags = is_true_row[:k_eff]
        eval_probs_list.append(probs_use)
        eval_labels_list.append(true_flags.astype(np.float64))

        true_perm = list(true_experts)
        rng.shuffle(true_perm)
        true_set = set(true_experts)
        used_ids: set[int] = set(true_set)
        t_pos = 0

        mapped: list[tuple[int, float, float]] = []
        for slot in range(k_eff):
            router_predictions += 1
            prob = float(probs_use[slot])
            if bool(true_flags[slot]):
                eid = true_perm[t_pos]
                t_pos += 1
                router_correct += 1
            else:
                eid = -1
                if lh.mispred_mode == "marginal" and marginal_cdfs is not None:
                    cdf = marginal_cdfs[target_layer]
                    attempts = 0
                    while attempts < 256:
                        cand = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                        if cand >= cfg.num_experts:
                            cand = cfg.num_experts - 1
                        if cand not in used_ids:
                            eid = cand
                            used_ids.add(cand)
                            break
                        attempts += 1
                else:
                    attempts = 0
                    while attempts < 256:
                        cand = int(rng.integers(0, cfg.num_experts))
                        if cand not in used_ids:
                            eid = cand
                            used_ids.add(cand)
                            break
                        attempts += 1
                if eid == -1:
                    for cand in range(cfg.num_experts):
                        if cand not in used_ids:
                            eid = cand
                            used_ids.add(cand)
                            break
            if eid != -1:
                mapped.append((eid, prob, norm_ent))
        return mapped

    def _try_pin_resident(target_l: int, eid: int, target_step: int, in_gpu: bool, in_ram: bool) -> None:
        nonlocal pins_applied
        if not lh.pin_prefetched:
            return
        if in_gpu:
            if eid in pin_gpu[target_l]:
                pin_gpu[target_l][eid] = max(pin_gpu[target_l][eid], target_step)
            elif len(pin_gpu[target_l]) < max_gpu_pins:
                pin_gpu[target_l][eid] = target_step
                pins_applied += 1
        elif in_ram:
            if eid in pin_ram[target_l]:
                pin_ram[target_l][eid] = max(pin_ram[target_l][eid], target_step)
            elif len(pin_ram[target_l]) < max_ram_pins:
                pin_ram[target_l][eid] = target_step
                pins_applied += 1

    for step in range(total_steps):
        t_idx = step // num_layers
        l_idx = step % num_layers
        experts = [int(e) for e in trace[t_idx][l_idx]]
        step_active = set(experts)

        step_start_ms = sim_time_ms
        nvme_bus.prune(step_start_ms)
        pcie_bus.prune(step_start_ms)
        _prune_pins(l_idx, before_step=step)

        if not lh.separate_stage:
            _materialize_shared(step_start_ms, step_now=step)
            stage_dedicated: dict[int, _StagedEntry] = {}
            # Pull in-flight shared prefetches targeting this step so partial hits wait cleanly.
            due_inflight: dict[int, _SharedPrefetch] = {}
            rem_inflight: list[_SharedPrefetch] = []
            for entry in shared_inflight:
                if entry.target_step == step:
                    due_inflight[entry.expert_id] = entry
                else:
                    rem_inflight.append(entry)
            shared_inflight[:] = rem_inflight
        else:
            stage_dedicated = staged_by_step.pop(step, {})
            due_inflight = {}

        step_gpu_hits = 0
        step_ram_hits = 0
        step_nvme_misses = 0
        demand_ram_count = 0
        demand_nvme_count = 0
        prefetch_wait_end_ms = step_start_ms

        for eid in experts:
            in_gpu = (eid in gpu_lru[l_idx]) if lh.base_policy == "lru" else (eid in gpu_set[l_idx])
            in_ram = (eid in ram_lru[l_idx]) if lh.base_policy == "lru" else (eid in ram_set[l_idx])

            if lh.separate_stage:
                staged = stage_dedicated.pop(eid, None)
                if in_gpu:
                    step_gpu_hits += 1
                    if lh.base_policy == "lru":
                        gpu_lru[l_idx].move_to_end(eid)
                    if staged is not None:
                        prefetch_wasted += 1
                        wasted_pcie_bytes += staged.pcie_bytes
                        wasted_nvme_bytes += staged.nvme_bytes
                elif staged is not None and staged.target_tier == "gpu":
                    step_gpu_hits += 1
                    prefetch_hits += 1
                    if staged.ready_at_ms <= step_start_ms:
                        prefetch_full_hits += 1
                    else:
                        prefetch_partial_hits += 1
                        prefetch_wait_end_ms = max(prefetch_wait_end_ms, staged.ready_at_ms)
                elif staged is not None and staged.target_tier == "ram":
                    step_ram_hits += 1
                    prefetch_hits += 1
                    if staged.ready_at_ms <= step_start_ms:
                        prefetch_full_hits += 1
                        demand_ram_count += 1
                    else:
                        prefetch_partial_hits += 1
                        _, p_end = pcie_bus.reserve(staged.ready_at_ms, pcie_ms)
                        prefetch_wait_end_ms = max(prefetch_wait_end_ms, p_end)
                    pcie_bytes += expert_bytes
                elif in_ram:
                    step_ram_hits += 1
                    pcie_bytes += expert_bytes
                    demand_ram_count += 1
                else:
                    step_nvme_misses += 1
                    nvme_bytes += expert_bytes
                    pcie_bytes += expert_bytes
                    demand_nvme_count += 1
            else:
                shared_hit_due = shared_unconsumed.pop((l_idx, eid), None)
                inflight_hit = due_inflight.pop(eid, None)

                if in_gpu:
                    step_gpu_hits += 1
                    if lh.base_policy == "lru":
                        gpu_lru[l_idx].move_to_end(eid)
                    if shared_hit_due is not None:
                        prefetch_hits += 1
                        prefetch_full_hits += 1
                    if inflight_hit is not None:
                        prefetch_wasted += 1
                        wasted_pcie_bytes += inflight_hit.pcie_bytes
                        wasted_nvme_bytes += inflight_hit.nvme_bytes
                elif inflight_hit is not None and inflight_hit.target_tier == "gpu":
                    step_gpu_hits += 1
                    prefetch_hits += 1
                    if inflight_hit.ready_at_ms <= step_start_ms:
                        prefetch_full_hits += 1
                    else:
                        prefetch_partial_hits += 1
                        prefetch_wait_end_ms = max(prefetch_wait_end_ms, inflight_hit.ready_at_ms)
                elif inflight_hit is not None and inflight_hit.target_tier == "ram":
                    step_ram_hits += 1
                    prefetch_hits += 1
                    if inflight_hit.ready_at_ms <= step_start_ms:
                        prefetch_full_hits += 1
                        demand_ram_count += 1
                    else:
                        prefetch_partial_hits += 1
                        _, p_end = pcie_bus.reserve(inflight_hit.ready_at_ms, pcie_ms)
                        prefetch_wait_end_ms = max(prefetch_wait_end_ms, p_end)
                    pcie_bytes += expert_bytes
                elif in_ram:
                    step_ram_hits += 1
                    if shared_hit_due is not None:
                        prefetch_hits += 1
                        prefetch_full_hits += 1
                    pcie_bytes += expert_bytes
                    demand_ram_count += 1
                else:
                    step_nvme_misses += 1
                    nvme_bytes += expert_bytes
                    pcie_bytes += expert_bytes
                    demand_nvme_count += 1

        if lh.separate_stage:
            for leftover in stage_dedicated.values():
                prefetch_wasted += 1
                wasted_pcie_bytes += leftover.pcie_bytes
                wasted_nvme_bytes += leftover.nvme_bytes
        else:
            # Mark any unconsumed shared-pool prefetches whose target_step == step as wasted.
            for leftover in due_inflight.values():
                prefetch_wasted += 1
                wasted_pcie_bytes += leftover.pcie_bytes
                wasted_nvme_bytes += leftover.nvme_bytes
            expired_keys = [
                key for key, entry in shared_unconsumed.items() if entry.target_step <= step
            ]
            for key in expired_keys:
                entry = shared_unconsumed.pop(key)
                prefetch_wasted += 1
                wasted_pcie_bytes += entry.pcie_bytes
                wasted_nvme_bytes += entry.nvme_bytes

        # Update persistent exclusive GPU/RAM caches after resolving demand hits/misses.
        if lh.base_policy == "lru":
            for eid in experts:
                _admit_lru(l_idx, eid, step_now=step, by_speculative=False)
            cur_gpu_occ = len(gpu_lru[l_idx])
            cur_ram_occ = len(ram_lru[l_idx])
        else:
            for eid in experts:
                freq[l_idx, eid] += 1
                last_used[l_idx, eid] = t_idx
            for eid in experts:
                if eid in gpu_set[l_idx]:
                    continue
                _admit_lfu(l_idx, eid, was_ram=(eid in ram_set[l_idx]), step_active=step_active, step_now=step)
            cur_gpu_occ = len(gpu_set[l_idx])
            cur_ram_occ = len(ram_set[l_idx])

        if cur_gpu_occ > max_gpu_occ:
            max_gpu_occ = cur_gpu_occ
        if cur_ram_occ > max_ram_occ:
            max_ram_occ = cur_ram_occ

        # Release pins that expire on this completed step.
        _prune_pins(l_idx, before_step=step + 1)

        # Advance shared NVMe/PCIe interval queues for demand transfers first.
        hbm_done_ms = step_start_ms + cfg.compute_overhead_ms + len(experts) * hbm_ms
        demand_done_ms = step_start_ms

        for _ in range(demand_ram_count):
            _, p_end = pcie_bus.reserve(step_start_ms, pcie_ms)
            if p_end > demand_done_ms:
                demand_done_ms = p_end

        for _ in range(demand_nvme_count):
            _, n_end = nvme_bus.reserve(step_start_ms, nvme_ms)
            _, p_end = pcie_bus.reserve(n_end, pcie_ms)
            if p_end > demand_done_ms:
                demand_done_ms = p_end

        if demand_ram_count > 0 or demand_nvme_count > 0:
            total_pcie_demand = (demand_ram_count + demand_nvme_count) * pcie_ms
            if demand_nvme_count > 0:
                uncontended_done_ms = step_start_ms + max(
                    total_pcie_demand,
                    demand_nvme_count * nvme_ms + pcie_ms,
                )
            else:
                uncontended_done_ms = step_start_ms + total_pcie_demand
            stall = demand_done_ms - uncontended_done_ms
            if stall > 1e-12:
                contention_stall_ms += stall

        step_end_ms = max(hbm_done_ms, demand_done_ms, prefetch_wait_end_ms)

        # Launch confidence- and entropy-gated lookahead prefetches for target_step.
        target_step = step + lh.lookahead_depth
        if lh.lookahead_depth > 0 and target_step < total_steps:
            target_t = target_step // num_layers
            target_l = target_step % num_layers
            target_true = [int(e) for e in trace[target_t][target_l]]
            preds = _map_predictions(step, target_l, target_true)
            target_stage = staged_by_step.setdefault(target_step, {}) if lh.separate_stage else {}
            existing_shared_ids = {
                e.expert_id for e in shared_inflight if e.target_step == target_step
            }
            issued_here = 0

            for eid, prob, norm_ent in preds:
                candidates_evaluated += 1
                if not _passes_gate(prob, norm_ent, lh.tau_p, lh.tau_h, lh.gate_mode):
                    continue
                candidates_passed_gate += 1

                in_target_gpu = (eid in gpu_lru[target_l]) if lh.base_policy == "lru" else (eid in gpu_set[target_l])
                in_target_ram = (eid in ram_lru[target_l]) if lh.base_policy == "lru" else (eid in ram_set[target_l])
                if in_target_gpu:
                    _try_pin_resident(target_l, eid, target_step, in_gpu=True, in_ram=False)
                    candidates_skipped_resident += 1
                    continue

                if issued_here >= prefetch_cap:
                    continue
                if lh.separate_stage:
                    if eid in target_stage:
                        continue
                else:
                    if eid in existing_shared_ids or (target_l, eid) in shared_unconsumed:
                        _try_pin_resident(target_l, eid, target_step, in_gpu=False, in_ram=in_target_ram)
                        continue

                if in_target_ram:
                    if cfg.gpu_slots == 0:
                        _try_pin_resident(target_l, eid, target_step, in_gpu=False, in_ram=True)
                        continue
                    if lh.bus_idle_only and not pcie_bus.is_idle(step_start_ms, pcie_ms):
                        _try_pin_resident(target_l, eid, target_step, in_gpu=False, in_ram=True)
                        candidates_skipped_bus_busy += 1
                        continue
                    _, ready = pcie_bus.reserve(step_start_ms, pcie_ms)
                    if lh.separate_stage:
                        target_stage[eid] = _StagedEntry(
                            target_step=target_step,
                            expert_id=eid,
                            target_tier="gpu",
                            ready_at_ms=ready,
                            pcie_bytes=expert_bytes,
                            nvme_bytes=0,
                        )
                    else:
                        shared_inflight.append(
                            _SharedPrefetch(
                                target_step=target_step,
                                target_layer=target_l,
                                expert_id=eid,
                                target_tier="gpu",
                                ready_at_ms=ready,
                                pcie_bytes=expert_bytes,
                                nvme_bytes=0,
                            )
                        )
                        existing_shared_ids.add(eid)
                    pcie_bytes += expert_bytes
                    prefetch_pcie_bytes += expert_bytes
                    prefetch_issued += 1
                    issued_here += 1
                else:
                    if lh.prefetch_nvme_to_gpu and cfg.gpu_slots > 0:
                        if lh.bus_idle_only and not nvme_bus.is_idle(step_start_ms, nvme_ms):
                            candidates_skipped_bus_busy += 1
                            continue
                        _, n_end = nvme_bus.reserve(step_start_ms, nvme_ms)
                        _, ready = pcie_bus.reserve(n_end, pcie_ms)
                        if lh.separate_stage:
                            target_stage[eid] = _StagedEntry(
                                target_step=target_step,
                                expert_id=eid,
                                target_tier="gpu",
                                ready_at_ms=ready,
                                pcie_bytes=expert_bytes,
                                nvme_bytes=expert_bytes,
                            )
                        else:
                            shared_inflight.append(
                                _SharedPrefetch(
                                    target_step=target_step,
                                    target_layer=target_l,
                                    expert_id=eid,
                                    target_tier="gpu",
                                    ready_at_ms=ready,
                                    pcie_bytes=expert_bytes,
                                    nvme_bytes=expert_bytes,
                                )
                            )
                            existing_shared_ids.add(eid)
                        nvme_bytes += expert_bytes
                        pcie_bytes += expert_bytes
                        prefetch_nvme_bytes += expert_bytes
                        prefetch_pcie_bytes += expert_bytes
                        prefetch_issued += 1
                        issued_here += 1
                    elif cfg.ram_slots > 0:
                        if lh.bus_idle_only and not nvme_bus.is_idle(step_start_ms, nvme_ms):
                            candidates_skipped_bus_busy += 1
                            continue
                        _, ready = nvme_bus.reserve(step_start_ms, nvme_ms)
                        if lh.separate_stage:
                            target_stage[eid] = _StagedEntry(
                                target_step=target_step,
                                expert_id=eid,
                                target_tier="ram",
                                ready_at_ms=ready,
                                pcie_bytes=0,
                                nvme_bytes=expert_bytes,
                            )
                        else:
                            shared_inflight.append(
                                _SharedPrefetch(
                                    target_step=target_step,
                                    target_layer=target_l,
                                    expert_id=eid,
                                    target_tier="ram",
                                    ready_at_ms=ready,
                                    pcie_bytes=0,
                                    nvme_bytes=expert_bytes,
                                )
                            )
                            existing_shared_ids.add(eid)
                        nvme_bytes += expert_bytes
                        prefetch_nvme_bytes += expert_bytes
                        prefetch_issued += 1
                        issued_here += 1

        step_latencies.append(step_end_ms - step_start_ms)
        sim_time_ms = step_end_ms

        gpu_hits += step_gpu_hits
        ram_hits += step_ram_hits
        nvme_misses += step_nvme_misses

    # Tail cleanup for any unconsumed speculative transfers.
    for leftover_map in staged_by_step.values():
        for leftover in leftover_map.values():
            prefetch_wasted += 1
            wasted_pcie_bytes += leftover.pcie_bytes
            wasted_nvme_bytes += leftover.nvme_bytes
    for leftover in shared_inflight:
        prefetch_wasted += 1
        wasted_pcie_bytes += leftover.pcie_bytes
        wasted_nvme_bytes += leftover.nvme_bytes
    for leftover in shared_unconsumed.values():
        prefetch_wasted += 1
        wasted_pcie_bytes += leftover.pcie_bytes
        wasted_nvme_bytes += leftover.nvme_bytes

    total_lookups = gpu_hits + ram_hits + nvme_misses
    gpu_hit_rate = gpu_hits / total_lookups
    ram_hit_rate = ram_hits / total_lookups
    nvme_miss_rate = nvme_misses / total_lookups
    mean_lat = float(np.mean(step_latencies))
    p95_lat = float(np.percentile(step_latencies, 95))
    total_lat = float(sim_time_ms)
    tokens_per_sec = (num_tokens / (total_lat / 1000.0)) if total_lat > 0.0 else 0.0

    if eval_probs_list:
        all_p = np.concatenate(eval_probs_list)
        all_y = np.concatenate(eval_labels_list)
        eval_ece, eval_brier = compute_ece_and_brier(all_p, all_y)
        mean_pred_prob = float(all_p.mean())
    else:
        eval_ece, eval_brier, mean_pred_prob = 0.0, 0.0, 0.0
    mean_norm_entropy = (entropy_sum / entropy_count) if entropy_count > 0 else 0.0

    base_res = PrefetchResult(
        policy="confident_lookahead",
        num_tokens=num_tokens,
        num_layers=num_layers,
        total_lookups=total_lookups,
        gpu_hits=gpu_hits,
        ram_hits=ram_hits,
        nvme_misses=nvme_misses,
        gpu_hit_rate=gpu_hit_rate,
        ram_hit_rate=ram_hit_rate,
        nvme_miss_rate=nvme_miss_rate,
        fast_tier_hit_rate=gpu_hit_rate + ram_hit_rate,
        pcie_bytes=pcie_bytes,
        nvme_bytes=nvme_bytes,
        mean_step_latency_ms=mean_lat,
        p95_step_latency_ms=p95_lat,
        total_latency_ms=total_lat,
        tokens_per_sec=tokens_per_sec,
        max_gpu_occupancy=max_gpu_occ,
        max_ram_occupancy=max_ram_occ,
        lookahead_depth=lh.lookahead_depth,
        p_hit=lh.p_hit,
        base_policy=lh.base_policy,
        router_predictions=router_predictions,
        router_correct=router_correct,
        prefetch_issued=prefetch_issued,
        prefetch_hits=prefetch_hits,
        prefetch_wasted=prefetch_wasted,
        prefetch_full_hits=prefetch_full_hits,
        prefetch_partial_hits=prefetch_partial_hits,
        prefetch_pcie_bytes=prefetch_pcie_bytes,
        prefetch_nvme_bytes=prefetch_nvme_bytes,
        wasted_pcie_bytes=wasted_pcie_bytes,
        wasted_nvme_bytes=wasted_nvme_bytes,
        contention_stall_ms=contention_stall_ms,
    )
    return ConfidentPrefetchResult(
        base=base_res,
        tau_p=lh.tau_p,
        tau_h=lh.tau_h,
        gate_mode=lh.gate_mode,
        bus_idle_only=lh.bus_idle_only,
        pin_prefetched=lh.pin_prefetched,
        separate_stage=lh.separate_stage,
        miscalibration_scale=lh.miscalibration_scale,
        candidates_evaluated=candidates_evaluated,
        candidates_passed_gate=candidates_passed_gate,
        candidates_skipped_resident=candidates_skipped_resident,
        candidates_skipped_bus_busy=candidates_skipped_bus_busy,
        pins_applied=pins_applied,
        pinned_evictions_prevented=pinned_evictions_prevented,
        pollution_evictions=pollution_evictions,
        prefetched_evicted_before_use=prefetched_evicted_before_use,
        eval_ece=eval_ece,
        eval_brier=eval_brier,
        mean_pred_prob=mean_pred_prob,
        mean_norm_entropy=mean_norm_entropy,
        cal_ece=cal.cal_ece if cal is not None else 0.0,
    )


def _fmt_pref_row(label: str, r: PrefetchResult, lru_tps: float, tau_p_s: str, tau_h_s: str, gate_s: str) -> str:
    rel = (r.tokens_per_sec / lru_tps) if lru_tps > 0.0 else 0.0
    pf_acc = "-" if r.prefetch_issued == 0 else f"{100.0 * r.prefetch_accuracy:.1f}%"
    wasted = f"{r.wasted_bandwidth_gb:.2f}" + ("*" if r.policy == "frequency_prefetch" and r.prefetch_issued > 0 else "")
    stall = f"{r.contention_stall_ms:.1f}" if r.policy in ("router_lookahead", "confident_lookahead") else "-"
    p_hit_s = "-" if r.policy in ("lru", "lfu", "frequency_prefetch") else f"{r.p_hit:.2f}"
    return (
        f"| {label} | {p_hit_s} | {tau_p_s} | {tau_h_s} | {r.tokens_per_sec:.2f} | {rel:.2f}x "
        f"| {100.0 * r.gpu_hit_rate:.1f}% | {100.0 * r.nvme_miss_rate:.1f}% | {gate_s} "
        f"| {pf_acc} | {wasted} | {stall} |"
    )


def _build_sweep_table(
    title: str,
    trace: Sequence[Sequence[Sequence[int]]],
    cfg: TierConfig,
    seed: int,
    p_hits: tuple[float, ...],
    tau_ps: tuple[float, ...],
) -> str:
    lru_res = aggregate_baseline_tiering(trace, cfg, policy="lru")
    lfu_res = aggregate_baseline_tiering(trace, cfg, policy="lfu")
    freq_res = aggregate_baseline_tiering(trace, cfg, policy="frequency_prefetch")
    lru_tps = lru_res.tokens_per_sec

    lines = [
        f"### {title}",
        "",
        "| Policy | p_hit | tau_p | tau_H | tok/s | vs LRU | GPU Hit | NVMe Miss | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_pref_row("`lru`", lru_res, lru_tps, "-", "-", "-"),
        _fmt_pref_row("`lfu`", lfu_res, lru_tps, "-", "-", "-"),
        _fmt_pref_row("`frequency_prefetch`", freq_res, lru_tps, "-", "-", "-"),
    ]
    for p_hit in p_hits:
        w1_eager = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=p_hit, seed=seed))
        w1_idle = simulate_router_lookahead(
            trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=p_hit, bus_idle_only=True, seed=seed)
        )
        lines.append(_fmt_pref_row("`wave1_eager`", w1_eager, lru_tps, "-", "-", "100.0%"))
        lines.append(_fmt_pref_row("`wave1_bus_idle`", w1_idle, lru_tps, "-", "-", "100.0%"))
        for tau_p in tau_ps:
            res = simulate_confident_lookahead(
                trace,
                cfg,
                ConfidentLookaheadConfig(
                    lookahead_depth=1,
                    p_hit=p_hit,
                    tau_p=tau_p,
                    tau_h=1.0,
                    bus_idle_only=False,
                    pin_prefetched=True,
                    separate_stage=True,
                    seed=seed,
                ),
            )
            lines.append(
                _fmt_pref_row(
                    "`conf_gate`",
                    res.base,
                    lru_tps,
                    f"{tau_p:.2f}",
                    "1.00",
                    f"{100.0 * res.gate_pass_rate:.1f}%",
                )
            )
        full = simulate_confident_lookahead(
            trace,
            cfg,
            ConfidentLookaheadConfig(
                lookahead_depth=1,
                p_hit=p_hit,
                tau_p=0.85,
                tau_h=0.85,
                gate_mode="and",
                bus_idle_only=True,
                pin_prefetched=True,
                separate_stage=True,
                seed=seed,
            ),
        )
        lines.append(
            _fmt_pref_row(
                "`conf+ent+idle+pin`",
                full.base,
                lru_tps,
                "0.85",
                "0.85",
                f"{100.0 * full.gate_pass_rate:.1f}%",
            )
        )
    return "\n".join(lines)


def run_benchmark() -> str:
    """Run Wave-2 confidence/entropy-gated MoE lookahead sweeps and return markdown tables."""
    torch.set_num_threads(1)

    num_tokens = 200
    num_layers = 12
    seed = 0
    base_cfg = TierConfig()
    warm_ram_cfg = TierConfig(ram_slots=256, nvme_bw_gbps=14.0, compute_overhead_ms=1.50)

    zipf_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=base_cfg,
        trace_type="zipf",
        alpha=1.25,
        seed=seed,
    )
    bursty_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=base_cfg,
        trace_type="bursty",
        burst_length=24,
        hot_pool_size=20,
        burst_prob=0.85,
        seed=seed,
    )

    p_hits = (0.50, 0.70, 0.85, 0.95)
    tau_ps = (0.00, 0.50, 0.70, 0.85, 0.95)

    cal_lines: list[str] = []
    for p_hit in p_hits:
        cal = fit_router_calibrator(base_cfg.num_experts, base_cfg.active_k, p_hit, snr_sigma=0.35, cal_seed=42)
        cal_lines.append(
            f"`p_hit={p_hit:.2f}` (val recall `{cal.cal_recall:.3f}`, ECE `{cal.cal_ece:.4f}`, Brier `{cal.cal_brier:.4f}`)"
        )

    sections: list[str] = [
        "### Wave-2 Confidence- & Entropy-Gated MoE Router-Lookahead (analytical simulation, not hardware measurement)",
        "",
        (
            f"Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
            f"`PyTorch {torch.__version__}`, `NumPy {np.__version__}`, CPU-only, 1 thread. "
            f"All throughput, latency, and bandwidth figures are analytical simulation, not hardware measurement."
        ),
        "",
        (
            f"Config: `num_experts={base_cfg.num_experts}`, `active_k={base_cfg.active_k}`, "
            f"`expert_size_mb={base_cfg.expert_size_mb}`, `gpu_slots={base_cfg.gpu_slots}`, "
            f"`ram_slots={base_cfg.ram_slots}`, `pcie_bw={base_cfg.pcie_bw_gbps:.0f}` GB/s, "
            f"`nvme_bw={base_cfg.nvme_bw_gbps:.0f}` GB/s, `num_layers={num_layers}`, "
            f"`num_tokens={num_tokens}`, `d=1`, `snr_sigma=0.35`, `base_policy=lfu`, `seed={seed}`."
        ),
        "",
        "Out-of-sample logistic calibrators (`(z_topk, H_norm) -> P(active)`): " + "; ".join(cal_lines) + ".",
        "",
        (
            "Note: `wave1_eager` and `wave1_bus_idle` call `moe_prefetch.simulate_router_lookahead` directly "
            "(matching Wave-1 verbatim). Asterisk (`*`) on `frequency_prefetch` marks unsplit PCIe+NVMe wasted bytes."
        ),
        "",
    ]

    sections.append(
        _build_sweep_table(
            "Table 1: Zipf trace — tau_p & gating sweep (alpha=1.25, ram_slots=128, nvme_bw=7 GB/s, d=1)",
            zipf_trace,
            base_cfg,
            seed,
            p_hits,
            tau_ps,
        )
    )
    sections.append("")

    sections.append(
        _build_sweep_table(
            "Table 2: Temporal-bursty trace — tau_p & gating sweep (burst_len=24, hot_pool=20, burst_prob=0.85, ram_slots=128, nvme_bw=7 GB/s, d=1)",
            bursty_trace,
            base_cfg,
            seed,
            p_hits,
            tau_ps,
        )
    )
    sections.append("")

    # Table 3: Entropy gating, gate mode (AND vs OR), top-m cap, and miscalibration ablation.
    zipf_lru = aggregate_baseline_tiering(zipf_trace, base_cfg, policy="lru").tokens_per_sec
    abl_lines = [
        "### Table 3: Entropy gating, gate mode, top-m cap, and miscalibration ablation (Zipf, d=1, ram_slots=128, nvme_bw=7 GB/s)",
        "",
        "| Variant | p_hit | tok/s | vs LRU | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) | Eval ECE | Mean H_norm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    abl_specs: list[tuple[str, ConfidentLookaheadConfig]] = []
    for p_hit in (0.50, 0.70):
        abl_specs.extend(
            [
                ("ungated (`tau_p=0.00, tau_H=1.00`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.0, tau_h=1.0, seed=seed)),
                ("prob only (`tau_p=0.85`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.85, tau_h=1.0, seed=seed)),
                ("entropy only (`tau_H=0.85`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.0, tau_h=0.85, seed=seed)),
                ("entropy only (`tau_H=0.75`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.0, tau_h=0.75, seed=seed)),
                ("AND (`tau_p=0.80, tau_H=0.80`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.80, tau_h=0.80, gate_mode="and", seed=seed)),
                ("OR (`tau_p=0.90, tau_H=0.60`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.90, tau_h=0.60, gate_mode="or", seed=seed)),
                ("top-m=2 (`tau_p=0.80, bus_idle`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.80, max_prefetch_per_layer=2, bus_idle_only=True, seed=seed)),
                ("full (`0.85/0.85, bus_idle, pin`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.85, tau_h=0.85, bus_idle_only=True, pin_prefetched=True, seed=seed)),
                ("miscalib 2.5x (`tau_p=0.85`)", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.85, tau_h=1.0, miscalibration_scale=2.5, seed=seed)),
            ]
        )
    for name, cfg_lh in abl_specs:
        r = simulate_confident_lookahead(zipf_trace, base_cfg, cfg_lh)
        pf_acc = "-" if r.base.prefetch_issued == 0 else f"{100.0 * r.prefetch_accuracy:.1f}%"
        abl_lines.append(
            f"| {name} | {cfg_lh.p_hit:.2f} | {r.tokens_per_sec:.2f} | {r.tokens_per_sec / zipf_lru:.2f}x "
            f"| {100.0 * r.gate_pass_rate:.1f}% | {pf_acc} | {r.wasted_bandwidth_gb:.2f} "
            f"| {r.contention_stall_ms:.1f} | {r.eval_ece:.4f} | {r.mean_norm_entropy:.3f} |"
        )
    sections.append("\n".join(abl_lines))
    sections.append("")

    # Table 4: Eviction pinning & staging isolation using traces.py Markov-bursty stream at d=2.
    markov_records = generate_bursty_trace(
        num_requests=25,
        include_expert_ids=True,
        num_experts=base_cfg.num_experts,
        active_k=base_cfg.active_k,
        expert_alpha=1.25,
        num_expert_regimes=4,
        regime_stay_prob=0.95,
        expert_tokens_per_request=16,
        seed=seed,
    )
    markov_trace = records_to_multilayer_trace(markov_records)
    markov_lru = aggregate_baseline_tiering(markov_trace, base_cfg, policy="lru").tokens_per_sec
    pin_lines = [
        "### Table 4: Staging isolation & eviction pinning on `traces.py` Markov-bursty stream (1 layer, 400 tok, d=2, p_hit=0.70)",
        "",
        "| Variant | tok/s | vs LRU | Prefetch Acc | Wasted BW (GB) | Contention (ms) | Pins | Evict Prev | Pollut Evict | Prefetch Evict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pin_variants = [
        ("shared_pool, pin=False, eager", ConfidentLookaheadConfig(lookahead_depth=2, p_hit=0.70, separate_stage=False, pin_prefetched=False, seed=seed)),
        ("shared_pool, pin=True, eager", ConfidentLookaheadConfig(lookahead_depth=2, p_hit=0.70, separate_stage=False, pin_prefetched=True, seed=seed)),
        ("shared_pool, pin=True, tau_p=0.85+idle", ConfidentLookaheadConfig(lookahead_depth=2, p_hit=0.70, tau_p=0.85, bus_idle_only=True, separate_stage=False, pin_prefetched=True, seed=seed)),
        ("separate_stage, pin=False, eager", ConfidentLookaheadConfig(lookahead_depth=2, p_hit=0.70, separate_stage=True, pin_prefetched=False, seed=seed)),
        ("separate_stage, pin=True, eager", ConfidentLookaheadConfig(lookahead_depth=2, p_hit=0.70, separate_stage=True, pin_prefetched=True, seed=seed)),
        ("separate_stage, pin=True, tau_p=0.85+idle", ConfidentLookaheadConfig(lookahead_depth=2, p_hit=0.70, tau_p=0.85, bus_idle_only=True, separate_stage=True, pin_prefetched=True, seed=seed)),
    ]
    for name, cfg_lh in pin_variants:
        r = simulate_confident_lookahead(markov_trace, base_cfg, cfg_lh)
        pf_acc = "-" if r.base.prefetch_issued == 0 else f"{100.0 * r.prefetch_accuracy:.1f}%"
        pin_lines.append(
            f"| {name} | {r.tokens_per_sec:.2f} | {r.tokens_per_sec / markov_lru:.2f}x | {pf_acc} "
            f"| {r.wasted_bandwidth_gb:.2f} | {r.contention_stall_ms:.1f} | {r.pins_applied} "
            f"| {r.pinned_evictions_prevented} | {r.pollution_evictions} | {r.prefetched_evicted_before_use} |"
        )
    sections.append("\n".join(pin_lines))
    sections.append("")

    # Table 5: Dual-NVMe warm-RAM compute-overlapped regime.
    warm_lru = aggregate_baseline_tiering(zipf_trace, warm_ram_cfg, policy="lru")
    warm_lfu = aggregate_baseline_tiering(zipf_trace, warm_ram_cfg, policy="lfu")
    warm_lines = [
        "### Table 5: Dual-NVMe warm-RAM compute-overlapped regime (Zipf, ram_slots=256, nvme_bw=14 GB/s, compute_overhead_ms=1.50, d=1)",
        "",
        "| Policy | p_hit | tau_p | tau_H | tok/s | vs LRU | GPU Hit | NVMe Miss | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_pref_row("`lru`", warm_lru, warm_lru.tokens_per_sec, "-", "-", "-"),
        _fmt_pref_row("`lfu`", warm_lfu, warm_lru.tokens_per_sec, "-", "-", "-"),
    ]
    for p_hit in p_hits:
        w1 = simulate_router_lookahead(zipf_trace, warm_ram_cfg, LookaheadConfig(lookahead_depth=1, p_hit=p_hit, seed=seed))
        warm_lines.append(_fmt_pref_row("`wave1_eager`", w1, warm_lru.tokens_per_sec, "-", "-", "100.0%"))
        for label, cfg_lh in (
            ("`conf_gate`", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.70, tau_h=1.0, seed=seed)),
            ("`conf_gate`", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.85, tau_h=1.0, seed=seed)),
            ("`conf+ent+idle+pin`", ConfidentLookaheadConfig(p_hit=p_hit, tau_p=0.70, tau_h=0.85, bus_idle_only=True, pin_prefetched=True, seed=seed)),
        ):
            r = simulate_confident_lookahead(zipf_trace, warm_ram_cfg, cfg_lh)
            warm_lines.append(
                _fmt_pref_row(
                    label,
                    r.base,
                    warm_lru.tokens_per_sec,
                    f"{cfg_lh.tau_p:.2f}",
                    f"{cfg_lh.tau_h:.2f}",
                    f"{100.0 * r.gate_pass_rate:.1f}%",
                )
            )
    sections.append("\n".join(warm_lines))
    return "\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
