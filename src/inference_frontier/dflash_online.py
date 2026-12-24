"""DFlash2 online drafter alignment simulator (analytical / Monte Carlo).

Extends ``inference_frontier.dflash_spec`` from fixed, position-invariant
acceptance rates to:
- Per-position acceptance vectors ``alpha[0..B-1]`` with exact expected
  emitted length ``tau = 1 + sum_{j=1..B} prod_{i=0..j-1} alpha[i]``.
- Capacity-conserving early-position loss decay ``gamma`` reweighting built on
  ``dflash_spec.early_position_weights``.
- Multi-regime drifting token streams (e.g. code -> prose -> JSON -> math ->
  noisy chat) producing ``dflash_spec.SpecVerifyResult`` objects.
- An online alignment controller combining right-censored EWMA per-position
  estimation, periodic tail probing, optimal block-size ``B`` selection, and
  two-sided CUSUM drift detection that triggers explicit-cost drafter refreshes
  and ``gamma`` retuning.

All timings, cycle costs, and speedups are analytical / Monte Carlo
simulations in units of target forward passes, NOT physical hardware
measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import platform
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from inference_frontier.dflash_spec import (
    SpecVerifyResult,
    early_position_weights,
    expected_accepted_length,
    simulate_dflash_vs_eagle,
)

POLICY_STATIC = "static"
POLICY_ADAPTIVE_B = "adaptive_b"
POLICY_ADAPTIVE_REFRESH = "adaptive_refresh"
VALID_POLICIES = (POLICY_STATIC, POLICY_ADAPTIVE_B, POLICY_ADAPTIVE_REFRESH)


@dataclass(frozen=True)
class DomainRegime:
    """Synthetic domain acceptance regime for drifting-stream simulation."""

    name: str
    aligned_alpha: Tuple[float, ...]
    unaligned_scale: float = 1.0
    unaligned_extra_decay: float = 0.0
    token_budget: int = 1600

    def __post_init__(self) -> None:
        if not self.aligned_alpha:
            raise ValueError("aligned_alpha must be non-empty")
        for idx, a in enumerate(self.aligned_alpha):
            if not (0.0 <= a <= 1.0):
                raise ValueError(f"aligned_alpha[{idx}]={a} must be in [0, 1]")
        if not (0.0 < self.unaligned_scale <= 1.5):
            raise ValueError(f"unaligned_scale must be in (0, 1.5], got {self.unaligned_scale}")
        if self.unaligned_extra_decay < 0.0:
            raise ValueError(
                f"unaligned_extra_decay must be non-negative, got {self.unaligned_extra_decay}"
            )
        if self.token_budget <= 0:
            raise ValueError(f"token_budget must be positive, got {self.token_budget}")


@dataclass(frozen=True)
class CostModel:
    """Analytical step-cycle cost model in units of one target decode pass.

    ``step_cost(B) = 1.0 + draft_base_cost + (draft_per_token_cost + verify_per_token_cost) * B``.

    With defaults ``(0.024, 0.002, 0.0)``, ``step_cost(8) == 1.04``, matching
    ``dflash_spec.simulate_dflash_vs_eagle(block_size=8, draft_cost_ratio=0.04)``.
    """

    draft_base_cost: float = 0.024
    draft_per_token_cost: float = 0.002
    verify_per_token_cost: float = 0.0
    refresh_cost_cycles: float = 20.0

    def __post_init__(self) -> None:
        if self.draft_base_cost < 0.0:
            raise ValueError("draft_base_cost must be non-negative")
        if self.draft_per_token_cost < 0.0:
            raise ValueError("draft_per_token_cost must be non-negative")
        if self.verify_per_token_cost < 0.0:
            raise ValueError("verify_per_token_cost must be non-negative")
        if self.refresh_cost_cycles < 0.0:
            raise ValueError("refresh_cost_cycles must be non-negative")

    @property
    def per_token_cost(self) -> float:
        return self.draft_per_token_cost + self.verify_per_token_cost

    def step_cost(self, block_size: int) -> float:
        if block_size < 0:
            raise ValueError(f"block_size must be non-negative, got {block_size}")
        if block_size == 0:
            return 1.0
        return 1.0 + self.draft_base_cost + self.per_token_cost * block_size


@dataclass(frozen=True)
class ControllerConfig:
    """Hyperparameters for the EWMA + CUSUM online alignment controller."""

    min_block_size: int = 1
    max_block_size: int = 12
    initial_block_size: int = 8
    initial_gamma: float = 4.0
    ref_gamma: float = 4.0
    ewma_alpha: float = 0.10
    warmup_ewma_alpha: float = 0.25
    warmup_steps: int = 28
    probe_interval: int = 24
    probe_step: int = 2
    cusum_slack: float = 0.60
    cusum_threshold: float = 7.0
    cooldown_steps: int = 40
    min_ref_obs: int = 10
    gamma_grid: Tuple[float, ...] = (1.5, 2.5, 4.0, 6.0, 8.0)
    gamma_logit_strength: float = 0.35

    def __post_init__(self) -> None:
        if self.min_block_size < 1 or self.max_block_size < self.min_block_size:
            raise ValueError("Invalid block size bounds")
        if not (self.min_block_size <= self.initial_block_size <= self.max_block_size):
            raise ValueError("initial_block_size must lie within [min_block_size, max_block_size]")
        if self.initial_gamma <= 0.0 or self.ref_gamma <= 0.0:
            raise ValueError("gamma values must be positive")
        if not (0.0 < self.ewma_alpha <= 1.0) or not (0.0 < self.warmup_ewma_alpha <= 1.0):
            raise ValueError("EWMA rates must lie in (0, 1]")
        if self.warmup_steps < 0 or self.cooldown_steps < 0 or self.probe_interval < 0:
            raise ValueError("Step counts must be non-negative")
        if self.min_ref_obs < 1:
            raise ValueError("min_ref_obs must be positive")
        if not self.gamma_grid or any(g <= 0.0 for g in self.gamma_grid):
            raise ValueError("gamma_grid must contain positive floats")


@dataclass
class OnlineSimResult:
    """Aggregate metrics returned by ``simulate_stream``."""

    policy: str
    workload: str
    seed: int
    total_tokens: int
    total_steps: int
    total_accepted: int
    effective_tau: float
    compute_cycles: float
    refresh_cycles: float
    total_cycles: float
    amortized_cycle_cost: float
    cost_per_token: float
    speedup_vs_ar: float
    refresh_count: int
    refresh_overhead_pct: float
    mean_block_size: float
    mean_gamma: float
    per_regime: Dict[str, Dict[str, float]] = field(default_factory=dict)
    final_ewma_alpha: Tuple[float, ...] = ()
    refresh_events: Tuple[Tuple[int, str, int, float], ...] = ()


def exponential_position_profile(
    max_block_size: int,
    alpha_0: float,
    pos_decay: float,
    min_alpha: float = 0.05,
    max_alpha: float = 0.99,
) -> Tuple[float, ...]:
    """Generate a monotonically decaying per-position acceptance vector."""
    if max_block_size <= 0:
        raise ValueError(f"max_block_size must be positive, got {max_block_size}")
    if not (0.0 <= alpha_0 <= 1.0):
        raise ValueError(f"alpha_0 must be in [0, 1], got {alpha_0}")
    if pos_decay <= 0.0:
        raise ValueError(f"pos_decay must be positive, got {pos_decay}")
    profile = []
    for k in range(max_block_size):
        val = alpha_0 * math.exp(-k / pos_decay)
        profile.append(min(max_alpha, max(min_alpha, val)))
    return tuple(profile)


def prefix_survival_probs(alpha_vec: Sequence[float]) -> Tuple[float, ...]:
    """Return survival probabilities ``S_0=1, S_j = prod_{i<j} alpha[i]``."""
    survival = [1.0]
    prod = 1.0
    for idx, a in enumerate(alpha_vec):
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"alpha_vec[{idx}]={a} must be in [0, 1]")
        prod *= float(a)
        survival.append(prod)
    return tuple(survival)


def expected_accepted_length_vec(alpha_vec: Sequence[float]) -> float:
    """Exact expected tokens emitted per verification step for per-position alphas.

    Equals ``1 + sum_{j=1..B} prod_{i=0..j-1} alpha[i]`` (accepted drafts plus
    one correction or bonus token). Reduces identically to
    ``dflash_spec.expected_accepted_length(B, alpha)`` when all slots share ``alpha``.
    """
    return float(sum(prefix_survival_probs(alpha_vec)))


def _logit(p: float, eps: float = 1e-4) -> float:
    pc = min(1.0 - eps, max(eps, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@lru_cache(maxsize=128)
def _gamma_log_ratio(n: int, gamma_key: float, ref_gamma_key: float) -> Tuple[float, ...]:
    w_new = early_position_weights(n, gamma=gamma_key, dtype=torch.float64)
    w_ref = early_position_weights(n, gamma=ref_gamma_key, dtype=torch.float64)
    w_new = w_new / w_new.sum()
    w_ref = w_ref / w_ref.sum()
    return tuple(torch.log(w_new / w_ref).tolist())


def apply_gamma_reweighting(
    base_alpha: Sequence[float],
    gamma: float,
    ref_gamma: float = 4.0,
    logit_strength: float = 0.35,
    min_alpha: float = 0.02,
    max_alpha: float = 0.99,
) -> Tuple[float, ...]:
    """Reallocate drafter acceptance across positions via ``early_position_weights``.

    Normalizes ``w_k(gamma) = exp(-k / gamma)`` and ``w_k(ref_gamma)`` to equal
    total mass across the drafter block, then shifts slot ``k``'s log-odds by
    ``logit_strength * log(w_norm_k(gamma) / w_norm_k(ref_gamma))``.

    This preserves total drafter capacity (no free lunch): lowering ``gamma``
    boosts early slots at the expense of late slots; raising ``gamma`` lifts
    late slots at a modest cost to slot 0. At ``gamma == ref_gamma``, the vector
    is returned unchanged (up to clamping bounds).
    """
    n = len(base_alpha)
    if n == 0:
        return ()
    if gamma <= 0.0 or ref_gamma <= 0.0:
        raise ValueError("gamma and ref_gamma must be positive")
    if math.isclose(gamma, ref_gamma, rel_tol=1e-12, abs_tol=1e-12) or logit_strength == 0.0:
        return tuple(min(max_alpha, max(min_alpha, float(a))) for a in base_alpha)

    log_ratio = _gamma_log_ratio(n, round(float(gamma), 9), round(float(ref_gamma), 9))

    out = []
    for k, a in enumerate(base_alpha):
        shifted = _sigmoid(_logit(a) + logit_strength * log_ratio[k])
        out.append(min(max_alpha, max(min_alpha, shifted)))
    return tuple(out)


def regime_acceptance_vector(
    regime: DomainRegime,
    aligned_to: Optional[str],
    gamma: float,
    ref_gamma: float = 4.0,
    logit_strength: float = 0.35,
) -> Tuple[float, ...]:
    """Compute effective per-position acceptance for a regime and drafter state."""
    base = []
    is_aligned = aligned_to == regime.name
    for k, a in enumerate(regime.aligned_alpha):
        if is_aligned:
            val = float(a)
        else:
            val = float(a) * regime.unaligned_scale * math.exp(-k * regime.unaligned_extra_decay)
        base.append(min(0.99, max(0.02, val)))
    return apply_gamma_reweighting(
        base, gamma=gamma, ref_gamma=ref_gamma, logit_strength=logit_strength
    )


def optimal_block_size(
    alpha_vec: Sequence[float],
    cost_model: CostModel,
    min_block_size: int = 1,
    max_block_size: Optional[int] = None,
) -> int:
    """Choose ``B`` maximizing analytical ``tau(alpha[:B]) / step_cost(B)``."""
    limit = len(alpha_vec) if max_block_size is None else min(len(alpha_vec), max_block_size)
    if min_block_size < 1 or limit < min_block_size:
        raise ValueError(f"Invalid block bounds [{min_block_size}, {limit}]")

    best_b = min_block_size
    best_rate = -1.0
    survival = 1.0
    tau = 1.0
    for k in range(limit):
        survival *= float(alpha_vec[k])
        tau += survival
        b = k + 1
        if b < min_block_size:
            continue
        rate = tau / cost_model.step_cost(b)
        if rate > best_rate + 1e-12:
            best_rate = rate
            best_b = b
    return best_b


def optimal_block_and_gamma(
    alpha_est: Sequence[float],
    current_gamma: float,
    cost_model: CostModel,
    gamma_grid: Sequence[float],
    min_block_size: int = 1,
    max_block_size: Optional[int] = None,
    logit_strength: float = 0.35,
) -> Tuple[int, float, float]:
    """Jointly optimize ``(B, gamma)`` from an EWMA estimate recorded at ``current_gamma``.

    Re-centers ``alpha_est`` directly from ``current_gamma`` to each candidate
    ``gamma`` via log-odds ratio (avoiding double-counting ``gamma``) and returns
    ``(best_block_size, best_gamma, best_expected_speedup)``.
    """
    best_b = min_block_size
    best_g = current_gamma
    best_rate = -1.0
    for g in gamma_grid:
        proj = apply_gamma_reweighting(
            alpha_est,
            gamma=g,
            ref_gamma=current_gamma,
            logit_strength=logit_strength,
        )
        b = optimal_block_size(
            proj,
            cost_model=cost_model,
            min_block_size=min_block_size,
            max_block_size=max_block_size,
        )
        rate = expected_accepted_length_vec(proj[:b]) / cost_model.step_cost(b)
        if rate > best_rate + 1e-12:
            best_rate = rate
            best_b = b
            best_g = float(g)
    return best_b, best_g, best_rate


def make_default_regimes(
    max_block_size: int = 12,
    tokens_per_regime: int = 1600,
) -> Tuple[DomainRegime, ...]:
    """Build the 5-regime drifting stream: code -> prose -> json -> math -> noisy_chat."""
    json_raw = exponential_position_profile(max_block_size, alpha_0=0.90, pos_decay=24.0)
    # Slightly steeper drop in the final slots simulates variable value fields after schema keys.
    json_alpha = tuple(
        min(0.99, max(0.05, v * (0.94 if k >= 7 else 1.0))) for k, v in enumerate(json_raw)
    )
    return (
        DomainRegime(
            name="code",
            aligned_alpha=exponential_position_profile(max_block_size, alpha_0=0.92, pos_decay=28.0),
            unaligned_scale=0.90,
            unaligned_extra_decay=0.03,
            token_budget=tokens_per_regime,
        ),
        DomainRegime(
            name="prose",
            aligned_alpha=exponential_position_profile(max_block_size, alpha_0=0.80, pos_decay=16.0),
            unaligned_scale=0.76,
            unaligned_extra_decay=0.05,
            token_budget=tokens_per_regime,
        ),
        DomainRegime(
            name="json",
            aligned_alpha=json_alpha,
            unaligned_scale=0.62,
            unaligned_extra_decay=0.08,
            token_budget=tokens_per_regime,
        ),
        DomainRegime(
            name="math",
            aligned_alpha=exponential_position_profile(max_block_size, alpha_0=0.76, pos_decay=11.0),
            unaligned_scale=0.64,
            unaligned_extra_decay=0.09,
            token_budget=tokens_per_regime,
        ),
        DomainRegime(
            name="noisy_chat",
            aligned_alpha=exponential_position_profile(max_block_size, alpha_0=0.46, pos_decay=5.5),
            unaligned_scale=0.74,
            unaligned_extra_decay=0.12,
            token_budget=tokens_per_regime,
        ),
    )


def make_stationary_regime(
    name: str = "code",
    max_block_size: int = 12,
    total_tokens: int = 8000,
) -> Tuple[DomainRegime, ...]:
    """Return a single stationary regime matching one entry from ``make_default_regimes``."""
    lookup = {r.name: r for r in make_default_regimes(max_block_size=max_block_size)}
    if name not in lookup:
        raise ValueError(f"Unknown regime {name!r}; expected one of {tuple(lookup)}")
    base = lookup[name]
    return (
        DomainRegime(
            name=base.name,
            aligned_alpha=base.aligned_alpha,
            unaligned_scale=base.unaligned_scale,
            unaligned_extra_decay=base.unaligned_extra_decay,
            token_budget=total_tokens,
        ),
    )


def _build_verify_result(
    alpha_vec: Sequence[float],
    draws: Sequence[float],
    probs_tensor: Optional[torch.Tensor] = None,
) -> SpecVerifyResult:
    block_size = len(alpha_vec)
    emitted: List[int] = []
    num_accepted = 0
    reject_index: Optional[int] = None
    bonus_token: Optional[int] = None

    for k in range(block_size):
        if draws[k] <= alpha_vec[k]:
            emitted.append(k + 1)
            num_accepted += 1
        else:
            reject_index = k
            emitted.append(0)
            break

    accepted_all = reject_index is None
    if accepted_all:
        bonus_token = block_size + 1
        emitted.append(bonus_token)

    probs = (
        torch.tensor(alpha_vec, dtype=torch.float64)
        if probs_tensor is None
        else probs_tensor
    )
    return SpecVerifyResult(
        tokens=torch.tensor(emitted, dtype=torch.long),
        num_accepted=num_accepted,
        accepted_all=accepted_all,
        reject_index=reject_index,
        bonus_token=bonus_token,
        accept_probs=probs,
    )


def sample_verify_result(
    alpha_vec: Sequence[float],
    generator: torch.Generator,
) -> SpecVerifyResult:
    """Sample a ``SpecVerifyResult`` obeying per-position acceptance ``alpha_vec``.

    Draws independent conditional Bernoulli acceptances ``u_k <= alpha_k`` up to
    the first rejection (emulating lossless speculative verification outcomes
    without materializing full vocabulary logit tensors on CPU).
    """
    block_size = len(alpha_vec)
    if block_size <= 0:
        raise ValueError("alpha_vec must be non-empty")

    draws = torch.rand(block_size, generator=generator, dtype=torch.float64).tolist()
    return _build_verify_result(alpha_vec, draws)


class OnlineDrafterController:
    """Online controller reading ``SpecVerifyResult`` streams.

    Policies:
    - ``static``: fixed ``initial_block_size`` and ``initial_gamma``, no refresh.
    - ``adaptive_b``: right-censored EWMA per-position estimator with periodic
      tail probing and optimal ``B`` selection; fixed ``gamma`` and no refresh.
    - ``adaptive_refresh``: adds standardized two-sided CUSUM drift detection
      over expected-vs-observed conditional residuals on sufficiently sampled
      slots (``ref_n >= min_ref_obs``). On drift trigger (respecting cooldown),
      requests a drafter refresh, resets ``gamma`` to ``ref_gamma`` for a short
      full-block re-measurement warmup, and then jointly locks ``(B*, gamma*)``
      and the new reference baseline.
    """

    def __init__(
        self,
        policy: str,
        cost_model: CostModel,
        config: ControllerConfig,
        initial_ref_alpha: Optional[Sequence[float]] = None,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unknown policy {policy!r}; expected one of {VALID_POLICIES}")
        self.policy = policy
        self.cost_model = cost_model
        self.config = config

        self.block_size = config.initial_block_size
        self.gamma = config.initial_gamma

        # Neutral-to-optimistic prior so early warmup probes cover the block cleanly.
        self.ewma_alpha_vec: List[float] = [0.75] * config.max_block_size
        self.obs_counts: List[int] = [0] * config.max_block_size
        self.ref_sum: List[float] = [0.0] * config.max_block_size
        self.ref_n: List[int] = [0] * config.max_block_size

        if initial_ref_alpha is not None:
            if len(initial_ref_alpha) != config.max_block_size:
                raise ValueError(
                    f"initial_ref_alpha length {len(initial_ref_alpha)} != max_block_size {config.max_block_size}"
                )
            self.ref_alpha_vec: Optional[List[float]] = [float(a) for a in initial_ref_alpha]
            self.ref_valid: List[bool] = [True] * config.max_block_size
            self.ewma_alpha_vec = [float(a) for a in initial_ref_alpha]
            self.obs_counts = [config.min_ref_obs] * config.max_block_size
            self.warmup_remaining = 0
        else:
            self.ref_alpha_vec = None
            self.ref_valid = [False] * config.max_block_size
            self.warmup_remaining = config.warmup_steps

        self.step_count = 0
        self.steps_since_refresh = 0
        self.cusum_neg = 0.0
        self.cusum_pos = 0.0
        self.pending_gamma_retune = False

    def _update_ewma(self, result: SpecVerifyResult, block_size: int) -> float:
        """Update only observed (uncensored) slots and return Wald-standardized z-score.

        Under the reference acceptance vector ``p_ref``, the stopped sum
        ``R_t = sum_{k=0..r_t} (p_ref[k] - y_k)`` has exact mean 0 and exact
        variance ``V_pre = sum_{k<B_t} S_k(p_ref) * p_ref[k] * (1 - p_ref[k])``
        (predictable quadratic variation computed before observing the step).
        Normalizing by ``sqrt(V_pre)`` avoids the optional-stopping bias caused
        by dividing by realized variance.
        """
        in_warmup = self.warmup_remaining > 0
        rate = self.config.warmup_ewma_alpha if in_warmup else self.config.ewma_alpha
        if result.accepted_all:
            observed_end = block_size - 1
        else:
            assert result.reject_index is not None
            observed_end = min(result.reject_index, block_size - 1)

        residual_sum = 0.0
        for k in range(observed_end + 1):
            y_k = 1.0 if (result.accepted_all or k < observed_end) else 0.0
            if in_warmup:
                self.ref_sum[k] += y_k
                self.ref_n[k] += 1
            elif self.ref_alpha_vec is not None and self.ref_valid[k]:
                residual_sum += self.ref_alpha_vec[k] - y_k
            if self.obs_counts[k] == 0:
                self.ewma_alpha_vec[k] = 0.5 * self.ewma_alpha_vec[k] + 0.5 * y_k
            else:
                self.ewma_alpha_vec[k] = (1.0 - rate) * self.ewma_alpha_vec[k] + rate * y_k
            self.obs_counts[k] += 1

        if in_warmup or self.ref_alpha_vec is None:
            return 0.0

        var_pre = 0.0
        survival = 1.0
        for k in range(block_size):
            if not self.ref_valid[k]:
                break
            p_ref = self.ref_alpha_vec[k]
            var_pre += survival * max(0.02, p_ref * (1.0 - p_ref))
            survival *= p_ref
        if var_pre <= 0.0:
            return 0.0
        return residual_sum / math.sqrt(var_pre)

    def _choose_block_size_with_probe(self) -> int:
        b_opt = optimal_block_size(
            self.ewma_alpha_vec,
            cost_model=self.cost_model,
            min_block_size=self.config.min_block_size,
            max_block_size=self.config.max_block_size,
        )
        if self.warmup_remaining > 0:
            return self.config.max_block_size
        if (
            self.config.probe_interval > 0
            and self.step_count % self.config.probe_interval == 0
            and b_opt < self.config.max_block_size
        ):
            return min(self.config.max_block_size, b_opt + self.config.probe_step)
        return b_opt

    def _lock_reference(self) -> None:
        ref = []
        valid = []
        for k in range(self.config.max_block_size):
            if self.ref_n[k] >= self.config.min_ref_obs:
                mean_k = self.ref_sum[k] / self.ref_n[k]
                ref.append(min(0.99, max(0.02, mean_k)))
                valid.append(True)
            else:
                ref.append(self.ewma_alpha_vec[k])
                valid.append(False)
        self.ref_alpha_vec = ref
        self.ref_valid = valid

    def observe(self, result: SpecVerifyResult, executed_block_size: int) -> Tuple[int, float, bool]:
        """Process one verification step and return ``(next_B, next_gamma, refresh_now)``."""
        self.step_count += 1
        self.steps_since_refresh += 1

        if self.policy == POLICY_STATIC:
            return self.config.initial_block_size, self.config.initial_gamma, False

        z_score = self._update_ewma(result, executed_block_size)
        refresh_now = False

        if self.warmup_remaining > 0:
            self.warmup_remaining -= 1
            if self.warmup_remaining == 0:
                self._lock_reference()
                if self.policy == POLICY_ADAPTIVE_REFRESH and self.pending_gamma_retune:
                    b_opt, g_opt, _ = optimal_block_and_gamma(
                        self.ewma_alpha_vec,
                        current_gamma=self.gamma,
                        cost_model=self.cost_model,
                        gamma_grid=self.config.gamma_grid,
                        min_block_size=self.config.min_block_size,
                        max_block_size=self.config.max_block_size,
                        logit_strength=self.config.gamma_logit_strength,
                    )
                    # Project both EWMA and reference curve to the chosen gamma without double-counting.
                    self.ewma_alpha_vec = list(
                        apply_gamma_reweighting(
                            self.ewma_alpha_vec,
                            gamma=g_opt,
                            ref_gamma=self.gamma,
                            logit_strength=self.config.gamma_logit_strength,
                        )
                    )
                    assert self.ref_alpha_vec is not None
                    self.ref_alpha_vec = list(
                        apply_gamma_reweighting(
                            self.ref_alpha_vec,
                            gamma=g_opt,
                            ref_gamma=self.gamma,
                            logit_strength=self.config.gamma_logit_strength,
                        )
                    )
                    self.gamma = g_opt
                    self.block_size = b_opt
                    self.pending_gamma_retune = False
                self.cusum_neg = 0.0
                self.cusum_pos = 0.0
                self.block_size = self._choose_block_size_with_probe()
                return self.block_size, self.gamma, False
            self.block_size = self.config.max_block_size
            return self.block_size, self.gamma, False

        if self.policy == POLICY_ADAPTIVE_REFRESH and self.ref_alpha_vec is not None:
            slack = self.config.cusum_slack
            self.cusum_neg = max(0.0, self.cusum_neg + z_score - slack)
            self.cusum_pos = max(0.0, self.cusum_pos - z_score - slack)
            can_refresh = self.steps_since_refresh >= self.config.cooldown_steps
            if can_refresh and max(self.cusum_neg, self.cusum_pos) > self.config.cusum_threshold:
                refresh_now = True
                self.cusum_neg = 0.0
                self.cusum_pos = 0.0
                self.steps_since_refresh = 0
                self.warmup_remaining = self.config.warmup_steps
                self.pending_gamma_retune = True
                self.gamma = self.config.ref_gamma
                # Reset per-position stats so the post-refresh warmup measures freshly.
                self.obs_counts = [0] * self.config.max_block_size
                self.ref_sum = [0.0] * self.config.max_block_size
                self.ref_n = [0] * self.config.max_block_size
                self.ref_alpha_vec = None
                self.ref_valid = [False] * self.config.max_block_size
                self.block_size = self.config.max_block_size
                return self.block_size, self.gamma, True

        self.block_size = self._choose_block_size_with_probe()
        return self.block_size, self.gamma, refresh_now


def simulate_stream(
    regimes: Sequence[DomainRegime],
    policy: str,
    cost_model: Optional[CostModel] = None,
    controller_cfg: Optional[ControllerConfig] = None,
    initial_aligned_regime: Optional[str] = None,
    initial_ref_alpha: Optional[Sequence[float]] = None,
    workload_name: str = "drifting",
    seed: int = 0,
) -> OnlineSimResult:
    """Run a Monte Carlo token-stream simulation over one or more domain regimes."""
    if not regimes:
        raise ValueError("regimes must be non-empty")
    cm = CostModel() if cost_model is None else cost_model
    cfg = ControllerConfig() if controller_cfg is None else controller_cfg
    aligned_to: Optional[str] = regimes[0].name if initial_aligned_regime is None else initial_aligned_regime

    controller = OnlineDrafterController(
        policy=policy,
        cost_model=cm,
        config=cfg,
        initial_ref_alpha=initial_ref_alpha,
    )
    gen = torch.Generator().manual_seed(seed)
    rand_buf: List[float] = []
    rand_idx = 0
    buf_size = 4096

    vec_cache: Dict[Tuple[str, Optional[str], float], Tuple[Tuple[float, ...], torch.Tensor]] = {}

    def _get_step_alpha(regime: DomainRegime, cur_aligned: Optional[str], g: float) -> Tuple[Tuple[float, ...], torch.Tensor]:
        key = (regime.name, cur_aligned, round(g, 9))
        cached = vec_cache.get(key)
        if cached is not None:
            return cached
        vec = regime_acceptance_vector(
            regime=regime,
            aligned_to=cur_aligned,
            gamma=g,
            ref_gamma=cfg.ref_gamma,
            logit_strength=cfg.gamma_logit_strength,
        )
        t = torch.tensor(vec, dtype=torch.float64)
        vec_cache[key] = (vec, t)
        return vec, t

    total_tokens = 0
    total_steps = 0
    total_accepted = 0
    compute_cycles = 0.0
    refresh_cycles = 0.0
    refresh_count = 0
    sum_block_size = 0.0
    sum_gamma = 0.0
    refresh_events: List[Tuple[int, str, int, float]] = []
    per_regime: Dict[str, Dict[str, float]] = {}

    cur_b = controller.block_size
    cur_gamma = controller.gamma

    for regime in regimes:
        emitted_in_regime = 0
        reg_steps = 0
        reg_accepted = 0
        reg_compute = 0.0
        reg_refresh = 0.0
        reg_refreshes = 0
        reg_b_sum = 0.0
        reg_g_sum = 0.0

        while emitted_in_regime < regime.token_budget:
            if rand_idx + cur_b > len(rand_buf):
                rand_buf = torch.rand(buf_size, generator=gen, dtype=torch.float64).tolist()
                rand_idx = 0
            draws = rand_buf[rand_idx : rand_idx + cur_b]
            rand_idx += cur_b

            full_alpha, full_tensor = _get_step_alpha(regime, aligned_to, cur_gamma)
            result = _build_verify_result(full_alpha[:cur_b], draws, probs_tensor=full_tensor[:cur_b])

            step_tokens = int(result.tokens.numel())
            step_c = cm.step_cost(cur_b)

            emitted_in_regime += step_tokens
            reg_steps += 1
            reg_accepted += result.num_accepted
            reg_compute += step_c
            reg_b_sum += cur_b
            reg_g_sum += cur_gamma

            total_tokens += step_tokens
            total_steps += 1
            total_accepted += result.num_accepted
            compute_cycles += step_c
            sum_block_size += cur_b
            sum_gamma += cur_gamma

            next_b, next_gamma, refresh_now = controller.observe(result, executed_block_size=cur_b)
            if refresh_now:
                aligned_to = regime.name
                refresh_cycles += cm.refresh_cost_cycles
                reg_refresh += cm.refresh_cost_cycles
                refresh_count += 1
                reg_refreshes += 1
                refresh_events.append((total_steps, regime.name, next_b, next_gamma))

            cur_b = next_b
            cur_gamma = next_gamma

        reg_total = reg_compute + reg_refresh
        per_regime[regime.name] = {
            "tokens": float(emitted_in_regime),
            "steps": float(reg_steps),
            "effective_tau": emitted_in_regime / reg_steps,
            "mean_block_size": reg_b_sum / reg_steps,
            "mean_gamma": reg_g_sum / reg_steps,
            "compute_cycles": reg_compute,
            "refresh_cycles": reg_refresh,
            "total_cycles": reg_total,
            "amortized_cycle_cost": reg_total / reg_steps,
            "speedup_vs_ar": emitted_in_regime / reg_total,
            "refreshes": float(reg_refreshes),
        }

    total_cycles = compute_cycles + refresh_cycles
    return OnlineSimResult(
        policy=policy,
        workload=workload_name,
        seed=seed,
        total_tokens=total_tokens,
        total_steps=total_steps,
        total_accepted=total_accepted,
        effective_tau=total_tokens / total_steps,
        compute_cycles=compute_cycles,
        refresh_cycles=refresh_cycles,
        total_cycles=total_cycles,
        amortized_cycle_cost=total_cycles / total_steps,
        cost_per_token=total_cycles / total_tokens,
        speedup_vs_ar=total_tokens / total_cycles,
        refresh_count=refresh_count,
        refresh_overhead_pct=100.0 * refresh_cycles / total_cycles if total_cycles > 0.0 else 0.0,
        mean_block_size=sum_block_size / total_steps,
        mean_gamma=sum_gamma / total_steps,
        per_regime=per_regime,
        final_ewma_alpha=tuple(controller.ewma_alpha_vec),
        refresh_events=tuple(refresh_events),
    )


def _aggregate_results(results: Sequence[OnlineSimResult]) -> Dict[str, float]:
    n = len(results)
    mean_sp = sum(r.speedup_vs_ar for r in results) / n
    var_sp = sum((r.speedup_vs_ar - mean_sp) ** 2 for r in results) / n
    return {
        "effective_tau": sum(r.effective_tau for r in results) / n,
        "mean_block_size": sum(r.mean_block_size for r in results) / n,
        "mean_gamma": sum(r.mean_gamma for r in results) / n,
        "amortized_cycle_cost": sum(r.amortized_cycle_cost for r in results) / n,
        "cost_per_token": sum(r.cost_per_token for r in results) / n,
        "speedup_vs_ar": mean_sp,
        "speedup_std": math.sqrt(var_sp),
        "refresh_count": sum(r.refresh_count for r in results) / n,
        "refresh_overhead_pct": sum(r.refresh_overhead_pct for r in results) / n,
    }


def _policy_label(policy: str) -> str:
    return {
        POLICY_STATIC: "Static (`B=8, γ=4.0`)",
        POLICY_ADAPTIVE_B: "Adaptive `B` only",
        POLICY_ADAPTIVE_REFRESH: "Adaptive `B` + refresh (`γ`)",
    }[policy]


def run_benchmark(num_seeds: int = 5) -> str:
    """Run the DFlash2 online alignment benchmark and return markdown tables.

    All reported metrics are analytical / Monte Carlo simulations in target
    forward-pass units, NOT physical GPU/CPU hardware measurements.
    """
    torch.set_num_threads(1)

    seeds = list(range(num_seeds))
    cfg = ControllerConfig()
    b1_cost = CostModel(draft_base_cost=0.024, draft_per_token_cost=0.002, verify_per_token_cost=0.0, refresh_cost_cycles=20.0)
    batched_cost = CostModel(draft_base_cost=0.024, draft_per_token_cost=0.004, verify_per_token_cost=0.008, refresh_cost_cycles=20.0)

    # Static dflash_spec.py reference (position-invariant alpha=0.78, B=8, draft_cost=0.04)
    static_ref = simulate_dflash_vs_eagle(
        block_size=8,
        accept_rate_dflash=0.78,
        accept_rate_eagle=0.80,
        draft_cost_ratio=0.04,
        serial_steps_eagle=4,
    )
    tau_check = expected_accepted_length(8, 0.78)
    assert math.isclose(tau_check, static_ref["tau_dflash"], rel_tol=1e-12)

    drifting_regimes = make_default_regimes(max_block_size=cfg.max_block_size, tokens_per_regime=1600)
    code_ref = drifting_regimes[0].aligned_alpha
    stat_in = make_stationary_regime("code", max_block_size=cfg.max_block_size, total_tokens=8000)
    stat_ood = make_stationary_regime("math", max_block_size=cfg.max_block_size, total_tokens=8000)

    # 1. Stationary streams (in-domain code + out-of-domain math starting from code drafter)
    stat_rows = []
    for label, regimes, init_aligned in [
        ("Stationary `code` (in-domain)", stat_in, "code"),
        ("Stationary `math` (OOD from `code`)", stat_ood, "code"),
    ]:
        for policy in VALID_POLICIES:
            runs = [
                simulate_stream(
                    regimes, policy=policy, cost_model=b1_cost, controller_cfg=cfg,
                    initial_aligned_regime=init_aligned, initial_ref_alpha=code_ref,
                    workload_name=label, seed=s,
                )
                for s in seeds
            ]
            agg = _aggregate_results(runs)
            stat_rows.append(
                f"| {label} | {_policy_label(policy)} | {agg['effective_tau']:.2f} | "
                f"{agg['mean_block_size']:.2f} | {agg['mean_gamma']:.2f} | "
                f"{agg['amortized_cycle_cost']:.3f} | **{agg['speedup_vs_ar']:.2f}×** ± {agg['speedup_std']:.2f} | "
                f"{agg['refresh_count']:.1f} | {agg['refresh_overhead_pct']:.2f}% |"
            )

    # 2. Multi-regime drifting stream under B=1 (1.04 at B=8) and batched (1.12 at B=8) costs
    drift_rows = []
    drift_b1_by_policy: Dict[str, List[OnlineSimResult]] = {}
    for cost_label, cm in [
        ("B=1 (`c(8)=1.04`)", b1_cost),
        ("Batched (`c(8)=1.12`)", batched_cost),
    ]:
        for policy in VALID_POLICIES:
            runs = [
                simulate_stream(
                    drifting_regimes, policy=policy, cost_model=cm, controller_cfg=cfg,
                    initial_aligned_regime="code", initial_ref_alpha=code_ref,
                    workload_name=cost_label, seed=s,
                )
                for s in seeds
            ]
            if cost_label.startswith("B=1"):
                drift_b1_by_policy[policy] = runs
            agg = _aggregate_results(runs)
            drift_rows.append(
                f"| {cost_label} | {_policy_label(policy)} | {agg['effective_tau']:.2f} | "
                f"{agg['mean_block_size']:.2f} | {agg['mean_gamma']:.2f} | "
                f"{agg['amortized_cycle_cost']:.3f} | **{agg['speedup_vs_ar']:.2f}×** ± {agg['speedup_std']:.2f} | "
                f"{agg['refresh_count']:.1f} | {agg['refresh_overhead_pct']:.2f}% |"
            )

    # 3. Per-regime breakdown on drifting stream (B=1 cost)
    regime_rows = []
    for reg in drifting_regimes:
        for policy in VALID_POLICIES:
            runs = drift_b1_by_policy[policy]
            tau = sum(r.per_regime[reg.name]["effective_tau"] for r in runs) / num_seeds
            b_avg = sum(r.per_regime[reg.name]["mean_block_size"] for r in runs) / num_seeds
            g_avg = sum(r.per_regime[reg.name]["mean_gamma"] for r in runs) / num_seeds
            sp = sum(r.per_regime[reg.name]["speedup_vs_ar"] for r in runs) / num_seeds
            cyc = sum(r.per_regime[reg.name]["amortized_cycle_cost"] for r in runs) / num_seeds
            rf = sum(r.per_regime[reg.name]["refreshes"] for r in runs) / num_seeds
            regime_rows.append(
                f"| `{reg.name}` | {_policy_label(policy)} | {tau:.2f} | {b_avg:.2f} | "
                f"{g_avg:.2f} | {cyc:.3f} | {sp:.2f}× | {rf:.1f} |"
            )

    # 4. Refresh-cost sensitivity sweep on drifting stream (B=1 cost)
    sweep_rows = []
    base_adaptive_b = _aggregate_results(drift_b1_by_policy[POLICY_ADAPTIVE_B])
    for rc in (5.0, 20.0, 60.0, 150.0, 300.0, 600.0):
        cm_s = CostModel(
            draft_base_cost=b1_cost.draft_base_cost,
            draft_per_token_cost=b1_cost.draft_per_token_cost,
            verify_per_token_cost=b1_cost.verify_per_token_cost,
            refresh_cost_cycles=rc,
        )
        runs = [
            simulate_stream(
                drifting_regimes, policy=POLICY_ADAPTIVE_REFRESH, cost_model=cm_s,
                controller_cfg=cfg, initial_aligned_regime="code", initial_ref_alpha=code_ref,
                workload_name=f"rc={rc}", seed=s,
            )
            for s in seeds
        ]
        agg = _aggregate_results(runs)
        delta_pct = 100.0 * (agg["speedup_vs_ar"] / base_adaptive_b["speedup_vs_ar"] - 1.0)
        sweep_rows.append(
            f"| {rc:.0f} | {agg['effective_tau']:.2f} | {agg['amortized_cycle_cost']:.3f} | "
            f"**{agg['speedup_vs_ar']:.2f}×** | {delta_pct:+.1f}% | {agg['refresh_count']:.1f} | "
            f"{agg['refresh_overhead_pct']:.2f}% |"
        )

    # 5. Exact closed-form analytical bounds per regime (zero noise)
    bound_rows = []
    for reg in drifting_regimes:
        unaligned_vec = regime_acceptance_vector(
            reg, aligned_to="code", gamma=cfg.ref_gamma, ref_gamma=cfg.ref_gamma,
            logit_strength=cfg.gamma_logit_strength,
        )
        tau_static_unaligned = expected_accepted_length_vec(unaligned_vec[:8])
        sp_static_unaligned = tau_static_unaligned / b1_cost.step_cost(8)

        aligned_base = regime_acceptance_vector(
            reg, aligned_to=reg.name, gamma=cfg.ref_gamma, ref_gamma=cfg.ref_gamma,
            logit_strength=cfg.gamma_logit_strength,
        )
        b_opt, g_opt, sp_oracle = optimal_block_and_gamma(
            aligned_base,
            current_gamma=cfg.ref_gamma,
            cost_model=b1_cost,
            gamma_grid=cfg.gamma_grid,
            min_block_size=cfg.min_block_size,
            max_block_size=cfg.max_block_size,
            logit_strength=cfg.gamma_logit_strength,
        )
        aligned_opt = regime_acceptance_vector(
            reg, aligned_to=reg.name, gamma=g_opt, ref_gamma=cfg.ref_gamma,
            logit_strength=cfg.gamma_logit_strength,
        )
        tau_oracle = expected_accepted_length_vec(aligned_opt[:b_opt])
        bound_rows.append(
            f"| `{reg.name}` | {unaligned_vec[0]:.2f} / {unaligned_vec[-1]:.2f} | "
            f"{tau_static_unaligned:.2f} | {sp_static_unaligned:.2f}× | "
            f"{b_opt} | {g_opt:.1f} | {tau_oracle:.2f} | **{sp_oracle:.2f}×** |"
        )

    return "\n".join(
        [
            "### DFlash2 Online Drafter Alignment Simulation",
            "",
            f"> **analytical simulation, not hardware measurement.** Monte Carlo + closed-form simulation "
            f"on `{platform.machine()}` (`Python {platform.python_version()}`, `PyTorch {torch.__version__}`, "
            f"CPU-only, 1 thread, `{num_seeds}` seeds, `8000` emitted tokens/stream). "
            f"All cycle costs are in units of 1 target decode forward pass.",
            "",
            f"Reference baseline from `dflash_spec.simulate_dflash_vs_eagle(B=8, α=0.78, draft_cost=0.04)`: "
            f"`τ = {static_ref['tau_dflash']:.2f}`, `cycle_cost = {static_ref['cycle_cost_dflash']:.2f}`, "
            f"**`{static_ref['speedup_dflash']:.2f}×`** vs. AR.",
            "",
            "#### 1. Stationary Streams (`B=1` Cost, `c(8)=1.04`, `refresh_cost=20` cycles)",
            "",
            "| Workload | Policy | Effective `τ` | Mean `B` | Mean `γ` | Amortized Cost/Step | Speedup vs. AR | Refreshes | Refresh Overhead |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *stat_rows,
            "",
            "#### 2. Multi-Regime Drifting Stream (`code → prose → json → math → noisy_chat`, `1600` tok/regime)",
            "",
            "| Cost Regime | Policy | Effective `τ` | Mean `B` | Mean `γ` | Amortized Cost/Step | Speedup vs. AR | Refreshes | Refresh Overhead |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *drift_rows,
            "",
            "#### 3. Per-Regime Breakdown on Drifting Stream (`B=1` Cost, Mean of Seeds)",
            "",
            "| Regime | Policy | Effective `τ` | Mean `B` | Mean `γ` | Amortized Cost/Step | Speedup vs. AR | Refreshes |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *regime_rows,
            "",
            "#### 4. Refresh-Cost Sensitivity Sweep (`B=1` Drifting Stream, vs. Adaptive `B` Only)",
            "",
            "| Refresh Cost (cycles) | Effective `τ` | Amortized Cost/Step | Speedup vs. AR | Δ vs. Adaptive `B` | Refreshes | Refresh Overhead |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            *sweep_rows,
            "",
            "#### 5. Exact Analytical Closed-Form Bounds per Regime (`B=1` Cost)",
            "",
            "| Regime | Unaligned `α[0] / α[11]` | Static Unaligned `τ` (`B=8`) | Static Unaligned Speedup | Oracle `B*` | Oracle `γ*` | Oracle `τ` | Oracle Speedup |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *bound_rows,
        ]
    )


if __name__ == "__main__":
    print(run_benchmark())
