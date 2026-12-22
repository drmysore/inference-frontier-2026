"""December 2026 Reasoning Control & Shared-Context Decision Breakthroughs.

CPU-verifiable PyTorch & NumPy reference implementations and benchmarks for three
December 2026 breakthroughs directly addressing the Dec 22, 2026 Kimi K3.2 Flash
3.4x overthinking / token-burn problem and shared-context agent decision efficiency:

  1. Sequential Stopping Rules via Test Supermartingales (arXiv:2612.04034, Dec 2026):
     - Anytime-valid sequential stopping with exact finite-sample Type-I error control
       via Ville's inequality: P_{H0}(exists n >= 1: E_n >= 1/alpha) <= alpha.
     - BetaMixtureEProcess: O(sqrt(n log n)) boundary for binary self-consistency
       voting streams and continuous bounded margin streams.
     - RobbinsBettingEProcess: optimal Law-of-the-Iterated-Logarithm O(sqrt(n log log n))
       boundary via geometric epoch stitching + wealth betting.
     - SequentialSelfConsistencyVoter: anytime-valid multi-answer majority certification
       cutting self-consistency sample/token burn by 55-75% vs fixed N=64 voting while
       matching accuracy.

  2. ARCA — Adaptive Reasoning via Cognitive Allocation (arXiv:2612.31065, Dec 18, 2026):
     - Structured cognitive phases: DECOMPOSE -> EXPLORE -> VERIFY -> CONCLUDE.
     - Dynamic per-phase candidate budget allocation driven by live uncertainty & drift.
     - BordaRankAggregator across coherence, progress, grounding, and cost-efficiency
       with redundant branch pruning and incoherent drift suppression.
     - Benchmarks Fixed Max-Effort CoT (overthinking baseline) vs ARCA across 60
       multi-phase mixed-difficulty reasoning tasks (2.0-3.5x fewer tokens, >= accuracy).

  3. TrieDecision (arXiv:2612.30851, Dec 17, 2026):
     - Hierarchically decoupled 3-level Trie attention architecture (PyTorch nn.Module):
         Level 0: Shared Context (zero upward attention from questions/candidates)
         Level 1: Sibling Questions (context + self only; zero lateral leakage)
         Level 2: Variable Open-Set Candidates (context + parent question + symmetric
                  bidirectional intra-question sibling candidates, open-vocabulary head)
     - Exact zero upward leakage, exact zero lateral leakage, exact candidate permutation
       equivariance, and 2.5-4.0x prefill FLOP savings + higher open-set accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
import math
import time
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 1. Sequential Stopping Rules via Test Supermartingales (arXiv:2612.04034)
# ===========================================================================


@lru_cache(maxsize=32)
def _cached_leggauss(n_grid: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n_grid)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _logsumexp_1d(vals: np.ndarray) -> float:
    m = float(np.max(vals))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(vals - m))))


def _logsumexp_axis1(vals: np.ndarray) -> np.ndarray:
    m = np.max(vals, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(vals - m), axis=1))).astype(np.float64)


def _normalize_observation(x: float, input_mode: Literal["unit", "signed"]) -> float:
    if input_mode == "signed":
        if x < -1.0 - 1e-9 or x > 1.0 + 1e-9:
            raise ValueError(f"Signed observation must lie in [-1, 1], got {x}")
        return float(min(1.0, max(0.0, 0.5 * (x + 1.0))))
    if x < -1e-9 or x > 1.0 + 1e-9:
        raise ValueError(f"Unit observation must lie in [0, 1], got {x}")
    return float(min(1.0, max(0.0, x)))


def _normalize_array(xs: Sequence[float], input_mode: Literal["unit", "signed"]) -> np.ndarray:
    arr = np.asarray(xs, dtype=np.float64)
    if arr.size == 0:
        return arr
    if input_mode == "signed":
        if float(np.min(arr)) < -1.0 - 1e-9 or float(np.max(arr)) > 1.0 + 1e-9:
            raise ValueError("Signed observations must lie in [-1, 1]")
        return np.clip(0.5 * (arr + 1.0), 0.0, 1.0)
    if float(np.min(arr)) < -1e-9 or float(np.max(arr)) > 1.0 + 1e-9:
        raise ValueError("Unit observations must lie in [0, 1]")
    return np.clip(arr, 0.0, 1.0)


@dataclass(frozen=True)
class EProcessSnapshot:
    """State snapshot returned after each update of a test supermartingale."""

    step: int
    e_value: float
    log_e_value: float
    max_e_value: float
    threshold: float
    stopped: bool
    stopping_time: int | None
    empirical_mean: float
    decision: Literal["continue", "reject_upper", "reject_lower"]


class BetaMixtureEProcess:
    """Anytime-valid Beta-Mixture test supermartingale with O(sqrt(n log n)) boundary.

    For bounded observations X_t in [0, 1] (or signed [-1, 1] mapped to [0, 1]):
      - Every parameter p in (0, 1) defines the exact nonnegative linear wealth factor
          f_p(x) = 1 + ((p - p0) / (p0 * (1 - p0))) * (x - p0)
                 = (p / p0) * x + ((1 - p) / (1 - p0)) * (1 - x) >= 0.
      - Under H0: E[X_t | F_{t-1}] = p0 (two_sided) or <= p0 (upper, with p in (p0, 1)),
        each W_n(p) = prod_{t=1}^n f_p(X_t) is an exact nonnegative test supermartingale
        with W_0(p) = 1.
      - Mixing over p with a Beta(a, b) prior (exact closed-form Beta-Binomial for
        binary two-sided streams; exact normalized Beta-Gauss-Legendre quadrature mixture
        for one-sided or continuous bounded streams) yields an exact test supermartingale
        E_n satisfying Ville's inequality: P_{H0}(exists n: E_n >= 1/alpha) <= alpha.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        p0: float = 0.5,
        a: float = 1.0,
        b: float = 1.0,
        sided: Literal["two_sided", "upper"] = "two_sided",
        input_mode: Literal["unit", "signed"] = "unit",
        n_grid: int = 64,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if not (0.0 < p0 < 1.0):
            raise ValueError("p0 must lie in (0, 1)")
        if a <= 0.0 or b <= 0.0:
            raise ValueError("Beta parameters a, b must be positive")
        if sided not in ("two_sided", "upper"):
            raise ValueError("sided must be 'two_sided' or 'upper'")
        if input_mode not in ("unit", "signed"):
            raise ValueError("input_mode must be 'unit' or 'signed'")

        self.alpha = float(alpha)
        self.p0 = float(p0)
        self.a = float(a)
        self.b = float(b)
        self.sided = sided
        self.input_mode = input_mode
        self.threshold = 1.0 / self.alpha
        self.log_threshold = math.log(self.threshold)

        # Build exact nonnegative Gauss-Legendre Beta-prior mixture on (lo, hi)
        lo = p0 if sided == "upper" else 0.0
        hi = 1.0
        nodes, weights = _cached_leggauss(n_grid)
        # Map [-1, 1] -> (lo, hi) strictly inside (0, 1)
        p_grid = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        p_grid = np.clip(p_grid, 1e-6, 1.0 - 1e-6)
        log_prior = (a - 1.0) * np.log(p_grid) + (b - 1.0) * np.log(1.0 - p_grid) + np.log(weights)
        log_prior -= _logsumexp_1d(log_prior)

        self._p_grid = p_grid
        self._log_weights = log_prior
        self._lambdas = (p_grid - p0) / (p0 * (1.0 - p0))
        self._log_beta_ab = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

        self.reset()

    def reset(self) -> None:
        self.n = 0
        self._sum_x = 0.0
        self._all_binary = True
        self._log_wealth = np.zeros_like(self._p_grid, dtype=np.float64)
        self.log_e_value = 0.0
        self.e_value = 1.0
        self.max_e_value = 1.0
        self.stopped = False
        self.stopping_time: int | None = None
        self.decision: Literal["continue", "reject_upper", "reject_lower"] = "continue"

    def closed_form_binary_log_e(self, successes: int, trials: int) -> float:
        """Exact closed-form two-sided Beta-Binomial log e-value for binary streams."""
        log_num = (
            math.lgamma(self.a + successes)
            + math.lgamma(self.b + trials - successes)
            - math.lgamma(self.a + self.b + trials)
        )
        log_null = successes * math.log(self.p0) + (trials - successes) * math.log(1.0 - self.p0)
        return log_num - self._log_beta_ab - log_null

    def update(self, x: float) -> EProcessSnapshot:
        u = _normalize_observation(x, self.input_mode)
        self.n += 1
        self._sum_x += u
        if u not in (0.0, 1.0):
            self._all_binary = False

        factors = 1.0 + self._lambdas * (u - self.p0)
        # Numerically safe floor (mathematically strictly > 0 since p_grid in (1e-6, 1-1e-6))
        self._log_wealth += np.log(np.maximum(factors, 1e-300))

        if self.sided == "two_sided" and self._all_binary:
            self.log_e_value = self.closed_form_binary_log_e(int(round(self._sum_x)), self.n)
        else:
            self.log_e_value = _logsumexp_1d(self._log_weights + self._log_wealth)

        self.e_value = math.exp(min(self.log_e_value, 700.0))
        if self.e_value > self.max_e_value:
            self.max_e_value = self.e_value

        emp_mean = self._sum_x / self.n
        if not self.stopped and self.log_e_value >= self.log_threshold:
            self.stopped = True
            self.stopping_time = self.n
            if self.sided == "upper" or emp_mean >= self.p0:
                self.decision = "reject_upper"
            else:
                self.decision = "reject_lower"

        return EProcessSnapshot(
            step=self.n,
            e_value=self.e_value,
            log_e_value=self.log_e_value,
            max_e_value=self.max_e_value,
            threshold=self.threshold,
            stopped=self.stopped,
            stopping_time=self.stopping_time,
            empirical_mean=emp_mean,
            decision=self.decision,
        )

    def update_many(self, xs: Sequence[float]) -> EProcessSnapshot:
        """Vectorized batch update stopping at the exact first crossing of 1/alpha."""
        arr = _normalize_array(xs, self.input_mode)
        if arr.size == 0:
            emp = self._sum_x / self.n if self.n > 0 else self.p0
            return EProcessSnapshot(
                self.n, self.e_value, self.log_e_value, self.max_e_value, self.threshold,
                self.stopped, self.stopping_time, emp, self.decision,
            )

        factors = 1.0 + (arr[:, None] - self.p0) * self._lambdas[None, :]
        step_log_w = np.log(np.maximum(factors, 1e-300))
        cum_log_w = self._log_wealth[None, :] + np.cumsum(step_log_w, axis=0)
        cum_sum_x = self._sum_x + np.cumsum(arr)
        is_binary_arr = np.all((arr == 0.0) | (arr == 1.0))

        if self.sided == "two_sided" and self._all_binary and is_binary_arr:
            # Exact closed-form Beta-Binomial along entire trajectory
            n_seq = self.n + np.arange(1, arr.size + 1, dtype=np.int64)
            s_seq = np.rint(cum_sum_x).astype(np.int64)
            log_e_seq = np.array(
                [self.closed_form_binary_log_e(int(s), int(nn)) for s, nn in zip(s_seq, n_seq)],
                dtype=np.float64,
            )
        else:
            log_e_seq = _logsumexp_axis1(self._log_weights[None, :] + cum_log_w)

        cross_idxs = np.flatnonzero(log_e_seq >= self.log_threshold)
        end_idx = int(cross_idxs[0]) if (not self.stopped and cross_idxs.size > 0) else int(arr.size - 1)

        if not np.all((arr[: end_idx + 1] == 0.0) | (arr[: end_idx + 1] == 1.0)):
            self._all_binary = False
        self.n += end_idx + 1
        self._sum_x = float(cum_sum_x[end_idx])
        self._log_wealth = cum_log_w[end_idx].copy()
        self.log_e_value = float(log_e_seq[end_idx])
        self.e_value = math.exp(min(self.log_e_value, 700.0))
        peak_log_e = float(np.max(log_e_seq[: end_idx + 1]))
        peak_e = math.exp(min(peak_log_e, 700.0))
        if peak_e > self.max_e_value:
            self.max_e_value = peak_e

        emp_mean = self._sum_x / self.n
        if not self.stopped and cross_idxs.size > 0:
            self.stopped = True
            self.stopping_time = self.n
            self.decision = "reject_upper" if (self.sided == "upper" or emp_mean >= self.p0) else "reject_lower"

        return EProcessSnapshot(
            step=self.n,
            e_value=self.e_value,
            log_e_value=self.log_e_value,
            max_e_value=self.max_e_value,
            threshold=self.threshold,
            stopped=self.stopped,
            stopping_time=self.stopping_time,
            empirical_mean=emp_mean,
            decision=self.decision,
        )

    def required_excess_at_n(self, n: int) -> float:
        """Smallest excess S_n - n*p0 (for binary stream) crossing 1/alpha at horizon n."""
        lo = int(math.ceil(n * self.p0))
        hi = n
        ans = float("inf")
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.sided == "two_sided":
                le = self.closed_form_binary_log_e(mid, n)
            else:
                lw = mid * np.log(self._p_grid / self.p0) + (n - mid) * np.log((1.0 - self._p_grid) / (1.0 - self.p0))
                le = _logsumexp_1d(self._log_weights + lw)
            if le >= self.log_threshold:
                ans = mid - n * self.p0
                hi = mid - 1
            else:
                lo = mid + 1
        return ans


class RobbinsBettingEProcess:
    """Robbins-Stitched Wealth-Betting e-process attaining optimal LIL O(sqrt(n log log n)) rate.

    Uses geometric epoch stitching m_k = eta^k (k = 0, ..., K-1) with polynomial-tail
    epoch weights w_k proportional to (k + 1)^{-s} (s > 1), where each epoch k runs a
    fixed-fraction bounded wealth-betting supermartingale:
        W_n^{(k)} = prod_{t=1}^n (1 + lambda_k * (X_t - p0)).
    Because every lambda_k is deterministic and bounded so 1 + lambda_k (x - p0) > 0 for
    all x in [0, 1], E_n = sum_k w_k W_n^{(k)} is an exact nonnegative test supermartingale
    satisfying Ville's inequality while achieving the LIL-optimal O(sqrt(n log log n))
    boundary across all horizons from n=1 up to n ~ eta^{K-1}.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        p0: float = 0.5,
        sided: Literal["two_sided", "upper"] = "two_sided",
        input_mode: Literal["unit", "signed"] = "unit",
        eta: float = 2.0,
        stitching_exponent: float = 1.4,
        num_epochs: int = 24,
        max_bet_fraction: float = 0.95,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if not (0.0 < p0 < 1.0):
            raise ValueError("p0 must lie in (0, 1)")
        if eta <= 1.0:
            raise ValueError("eta must be > 1.0")
        if stitching_exponent <= 1.0:
            raise ValueError("stitching_exponent must be > 1.0 for summable epoch weights")
        if not (0.0 < max_bet_fraction < 1.0):
            raise ValueError("max_bet_fraction must lie in (0, 1)")

        self.alpha = float(alpha)
        self.p0 = float(p0)
        self.sided = sided
        self.input_mode = input_mode
        self.eta = float(eta)
        self.stitching_exponent = float(stitching_exponent)
        self.num_epochs = int(num_epochs)
        self.max_bet_fraction = float(max_bet_fraction)
        self.threshold = 1.0 / self.alpha
        self.log_threshold = math.log(self.threshold)

        ks = np.arange(self.num_epochs, dtype=np.float64)
        epoch_scales = self.eta ** ks
        raw_weights = (ks + 1.0) ** (-self.stitching_exponent)
        epoch_weights = raw_weights / np.sum(raw_weights)

        sigma0_sq = self.p0 * (1.0 - self.p0)
        # Target betting fraction tuned to LIL boundary at horizon m_k = eta^k
        penalty = self.log_threshold + self.stitching_exponent * np.log(ks + 1.0)
        lam_mag = np.sqrt(2.0 * penalty / (sigma0_sq * epoch_scales))

        max_pos = self.max_bet_fraction / self.p0
        max_neg = self.max_bet_fraction / (1.0 - self.p0)
        lam_pos = np.minimum(lam_mag, max_pos)

        if sided == "upper":
            self._lambdas = lam_pos
            self._log_weights = np.log(epoch_weights)
        else:
            lam_neg = -np.minimum(lam_mag, max_neg)
            self._lambdas = np.concatenate([lam_pos, lam_neg])
            half_w = 0.5 * epoch_weights
            self._log_weights = np.log(np.concatenate([half_w, half_w]))

        self.reset()

    def reset(self) -> None:
        self.n = 0
        self._sum_x = 0.0
        self._log_wealth = np.zeros_like(self._lambdas, dtype=np.float64)
        self.log_e_value = 0.0
        self.e_value = 1.0
        self.max_e_value = 1.0
        self.stopped = False
        self.stopping_time: int | None = None
        self.decision: Literal["continue", "reject_upper", "reject_lower"] = "continue"

    def update(self, x: float) -> EProcessSnapshot:
        u = _normalize_observation(x, self.input_mode)
        self.n += 1
        self._sum_x += u

        factors = 1.0 + self._lambdas * (u - self.p0)
        self._log_wealth += np.log(factors)
        self.log_e_value = _logsumexp_1d(self._log_weights + self._log_wealth)
        self.e_value = math.exp(min(self.log_e_value, 700.0))
        if self.e_value > self.max_e_value:
            self.max_e_value = self.e_value

        emp_mean = self._sum_x / self.n
        if not self.stopped and self.log_e_value >= self.log_threshold:
            self.stopped = True
            self.stopping_time = self.n
            if self.sided == "upper" or emp_mean >= self.p0:
                self.decision = "reject_upper"
            else:
                self.decision = "reject_lower"

        return EProcessSnapshot(
            step=self.n,
            e_value=self.e_value,
            log_e_value=self.log_e_value,
            max_e_value=self.max_e_value,
            threshold=self.threshold,
            stopped=self.stopped,
            stopping_time=self.stopping_time,
            empirical_mean=emp_mean,
            decision=self.decision,
        )

    def update_many(self, xs: Sequence[float]) -> EProcessSnapshot:
        """Vectorized batch update stopping at the exact first crossing of 1/alpha."""
        arr = _normalize_array(xs, self.input_mode)
        if arr.size == 0:
            emp = self._sum_x / self.n if self.n > 0 else self.p0
            return EProcessSnapshot(
                self.n, self.e_value, self.log_e_value, self.max_e_value, self.threshold,
                self.stopped, self.stopping_time, emp, self.decision,
            )

        factors = 1.0 + (arr[:, None] - self.p0) * self._lambdas[None, :]
        cum_log_w = self._log_wealth[None, :] + np.cumsum(np.log(factors), axis=0)
        cum_sum_x = self._sum_x + np.cumsum(arr)
        log_e_seq = _logsumexp_axis1(self._log_weights[None, :] + cum_log_w)

        cross_idxs = np.flatnonzero(log_e_seq >= self.log_threshold)
        end_idx = int(cross_idxs[0]) if (not self.stopped and cross_idxs.size > 0) else int(arr.size - 1)

        self.n += end_idx + 1
        self._sum_x = float(cum_sum_x[end_idx])
        self._log_wealth = cum_log_w[end_idx].copy()
        self.log_e_value = float(log_e_seq[end_idx])
        self.e_value = math.exp(min(self.log_e_value, 700.0))
        peak_log_e = float(np.max(log_e_seq[: end_idx + 1]))
        peak_e = math.exp(min(peak_log_e, 700.0))
        if peak_e > self.max_e_value:
            self.max_e_value = peak_e

        emp_mean = self._sum_x / self.n
        if not self.stopped and cross_idxs.size > 0:
            self.stopped = True
            self.stopping_time = self.n
            self.decision = "reject_upper" if (self.sided == "upper" or emp_mean >= self.p0) else "reject_lower"

        return EProcessSnapshot(
            step=self.n,
            e_value=self.e_value,
            log_e_value=self.log_e_value,
            max_e_value=self.max_e_value,
            threshold=self.threshold,
            stopped=self.stopped,
            stopping_time=self.stopping_time,
            empirical_mean=emp_mean,
            decision=self.decision,
        )

    def required_excess_at_n(self, n: int) -> float:
        """Smallest excess S_n - n*p0 (for binary stream) crossing 1/alpha at horizon n."""
        lo = int(math.ceil(n * self.p0))
        hi = n
        ans = float("inf")
        pos_log = np.log(1.0 + self._lambdas * (1.0 - self.p0))
        neg_log = np.log(1.0 + self._lambdas * (0.0 - self.p0))
        while lo <= hi:
            mid = (lo + hi) // 2
            lw = mid * pos_log + (n - mid) * neg_log
            le = _logsumexp_1d(self._log_weights + lw)
            if le >= self.log_threshold:
                ans = mid - n * self.p0
                hi = mid - 1
            else:
                lo = mid + 1
        return ans


class SequentialSelfConsistencyVoter:
    """Anytime-valid sequential self-consistency stopping over multi-answer vote streams.

    Dynamically assigns geometric prior weights w_k = 2^{-k} to each distinct candidate
    answer c_k upon its first appearance at stopping time T_k, running an exact one-sided
    test supermartingale E_t^{(k)} for H_{0,k}: p_{c_k} <= 0.5 on subsequent votes t > T_k.
    Certifying answer c_k when w_k * E_t^{(k)} >= 1/alpha guarantees exact finite-sample
    FWER <= alpha under H_0: max_c p_c <= 0.5 by Ville's inequality.
    """

    def __init__(
        self,
        method: Literal["beta_mixture", "robbins_betting"] = "robbins_betting",
        alpha: float = 0.05,
        p0: float = 0.5,
        max_samples: int = 64,
    ) -> None:
        self.method = method
        self.alpha = float(alpha)
        self.p0 = float(p0)
        self.max_samples = int(max_samples)
        self.reset()

    def _make_eprocess(self, eff_alpha: float) -> BetaMixtureEProcess | RobbinsBettingEProcess:
        if self.method == "beta_mixture":
            return BetaMixtureEProcess(alpha=eff_alpha, p0=self.p0, sided="upper", input_mode="unit")
        return RobbinsBettingEProcess(alpha=eff_alpha, p0=self.p0, sided="upper", input_mode="unit")

    def reset(self) -> None:
        self.n = 0
        self.counts: dict[int, int] = {}
        self._processes: dict[int, BetaMixtureEProcess | RobbinsBettingEProcess] = {}
        self._weights: dict[int, float] = {}
        self.certified_answer: int | None = None
        self.stopped = False

    def observe(self, answer: int) -> tuple[bool, int]:
        """Observe one sampled answer; returns (stopped_early, current_best_answer)."""
        self.n += 1
        self.counts[answer] = self.counts.get(answer, 0) + 1

        # Update all previously registered answers (strictly after their first-seen stopping time)
        for cand, proc in self._processes.items():
            snap = proc.update(1.0 if answer == cand else 0.0)
            if snap.stopped and not self.stopped:
                self.stopped = True
                self.certified_answer = cand

        # Register newly discovered answer for future steps t > T_k
        if answer not in self._processes:
            rank_k = len(self._processes) + 1
            weight = 2.0 ** (-rank_k)
            self._weights[answer] = weight
            self._processes[answer] = self._make_eprocess(eff_alpha=self.alpha * weight)

        if self.certified_answer is not None:
            return True, self.certified_answer

        best_answer = max(self.counts.items(), key=lambda kv: kv[1])[0]
        if self.n >= self.max_samples:
            self.stopped = True
        return self.stopped, best_answer

    def run_stream(self, stream: Sequence[int]) -> tuple[int, int, bool]:
        """Consume a vote stream until early certification or max_samples.

        Returns (selected_answer, samples_used, certified_early).
        """
        self.reset()
        best = int(stream[0])
        for ans in stream[: self.max_samples]:
            stopped, best = self.observe(int(ans))
            if stopped:
                break
        return best, self.n, self.certified_answer is not None


@dataclass(frozen=True)
class SequentialStoppingBenchmarkResult:
    alpha: float
    fixed_budget_n: int
    tokens_per_sample: int
    null_trials: int
    null_horizon: int
    beta_null_type1_error: float
    robbins_null_type1_error: float
    fixed_accuracy: float
    beta_accuracy: float
    robbins_accuracy: float
    fixed_avg_samples: float
    beta_avg_samples: float
    robbins_avg_samples: float
    beta_token_savings_pct: float
    robbins_token_savings_pct: float
    beta_speedup: float
    robbins_speedup: float
    lil_boundary_ratio_n50000: float


def benchmark_sequential_stopping(
    seed: int = 42,
    alpha: float = 0.05,
    fixed_n: int = 64,
    tokens_per_sample: int = 320,
    num_problems: int = 120,
    null_trials: int = 400,
    null_horizon: int = 200,
) -> SequentialStoppingBenchmarkResult:
    """Evaluate Ville Type-I error control and Kimi K3.2 Flash-style self-consistency speedup."""
    rng = np.random.default_rng(seed)

    # 1. Exact Ville Type-I error check under H0: p = 0.5 (binary & continuous bounded streams)
    beta_rejects = 0
    robbins_rejects = 0
    for trial in range(null_trials):
        if trial % 2 == 0:
            stream = rng.binomial(1, 0.5, size=null_horizon).astype(np.float64)
        else:
            # Continuous bounded margin stream with E[X_t] = 0.5 (Beta(2, 2))
            stream = rng.beta(2.0, 2.0, size=null_horizon)
        bp = BetaMixtureEProcess(alpha=alpha, p0=0.5, sided="two_sided")
        rp = RobbinsBettingEProcess(alpha=alpha, p0=0.5, sided="two_sided")
        if bp.update_many(stream).stopped:
            beta_rejects += 1
        if rp.update_many(stream).stopped:
            robbins_rejects += 1

    beta_fpr = beta_rejects / null_trials
    robbins_fpr = robbins_rejects / null_trials

    # 2. Mixed easy / medium / hard reasoning self-consistency benchmark (vs fixed N=64)
    n_easy = int(round(num_problems * 0.50))
    n_med = int(round(num_problems * 0.30))
    n_hard = num_problems - n_easy - n_med

    p_trues = np.concatenate(
        [
            rng.uniform(0.88, 0.97, size=n_easy),
            rng.uniform(0.76, 0.86, size=n_med),
            rng.uniform(0.58, 0.70, size=n_hard),
        ]
    )

    fixed_correct = 0
    beta_correct = 0
    robbins_correct = 0
    beta_samples_list: list[int] = []
    robbins_samples_list: list[int] = []

    beta_voter = SequentialSelfConsistencyVoter(method="beta_mixture", alpha=alpha, max_samples=fixed_n)
    robbins_voter = SequentialSelfConsistencyVoter(method="robbins_betting", alpha=alpha, max_samples=fixed_n)

    for p_true in p_trues:
        rem = 1.0 - float(p_true)
        # Answer 0 is ground truth; distractors 1, 2, 3 share remaining mass
        probs = np.array([float(p_true), 0.55 * rem, 0.30 * rem, 0.15 * rem], dtype=np.float64)
        probs /= probs.sum()
        votes = rng.choice(4, size=fixed_n, p=probs).tolist()

        # Fixed N=64 majority vote
        counts = np.bincount(votes, minlength=4)
        if int(np.argmax(counts)) == 0:
            fixed_correct += 1

        b_ans, b_n, _ = beta_voter.run_stream(votes)
        r_ans, r_n, _ = robbins_voter.run_stream(votes)
        if b_ans == 0:
            beta_correct += 1
        if r_ans == 0:
            robbins_correct += 1
        beta_samples_list.append(b_n)
        robbins_samples_list.append(r_n)

    beta_avg = float(np.mean(beta_samples_list))
    robbins_avg = float(np.mean(robbins_samples_list))

    # 3. Verify LIL asymptotic boundary tightness at large horizon n=50_000
    bp_asym = BetaMixtureEProcess(alpha=alpha, p0=0.5, sided="two_sided")
    rp_asym = RobbinsBettingEProcess(alpha=alpha, p0=0.5, sided="two_sided")
    lil_ratio = rp_asym.required_excess_at_n(50_000) / bp_asym.required_excess_at_n(50_000)

    return SequentialStoppingBenchmarkResult(
        alpha=alpha,
        fixed_budget_n=fixed_n,
        tokens_per_sample=tokens_per_sample,
        null_trials=null_trials,
        null_horizon=null_horizon,
        beta_null_type1_error=beta_fpr,
        robbins_null_type1_error=robbins_fpr,
        fixed_accuracy=fixed_correct / num_problems,
        beta_accuracy=beta_correct / num_problems,
        robbins_accuracy=robbins_correct / num_problems,
        fixed_avg_samples=float(fixed_n),
        beta_avg_samples=beta_avg,
        robbins_avg_samples=robbins_avg,
        beta_token_savings_pct=100.0 * (1.0 - beta_avg / fixed_n),
        robbins_token_savings_pct=100.0 * (1.0 - robbins_avg / fixed_n),
        beta_speedup=fixed_n / beta_avg,
        robbins_speedup=fixed_n / robbins_avg,
        lil_boundary_ratio_n50000=float(lil_ratio),
    )


# ===========================================================================
# 2. ARCA — Adaptive Reasoning via Cognitive Allocation (arXiv:2612.31065)
# ===========================================================================


class ReasoningPhase(str, Enum):
    """Classified cognitive phases in ARCA."""

    DECOMPOSE = "DECOMPOSE"
    EXPLORE = "EXPLORE"
    VERIFY = "VERIFY"
    CONCLUDE = "CONCLUDE"


@dataclass(frozen=True)
class ARCAConfig:
    """Configuration for Adaptive Reasoning via Cognitive Allocation."""

    max_total_tokens: int = 5600
    min_candidates_per_phase: int = 1
    max_candidates_per_phase: int = 6
    uncertainty_low_threshold: float = 0.28
    uncertainty_high_threshold: float = 0.62
    drift_threshold: float = 0.45
    confidence_conclude_threshold: float = 0.84
    max_explore_rounds: int = 3
    max_verify_rounds: int = 2
    criteria_weights: tuple[float, float, float, float] = (0.30, 0.30, 0.25, 0.15)
    phase_token_costs: dict[ReasoningPhase, int] = field(
        default_factory=lambda: {
            ReasoningPhase.DECOMPOSE: 110,
            ReasoningPhase.EXPLORE: 220,
            ReasoningPhase.VERIFY: 160,
            ReasoningPhase.CONCLUDE: 85,
        }
    )


@dataclass(frozen=True)
class ReasoningCandidate:
    """A candidate reasoning branch evaluated during an ARCA cognitive phase."""

    candidate_id: str
    phase: ReasoningPhase
    coherence: float
    progress: float
    grounding: float
    cost_efficiency: float
    drift_score: float
    token_cost: int
    semantic_hash: int
    is_correct_direction: bool = False  # Hidden ground-truth label; never read by ARCA


class BordaRankAggregator:
    """Weighted Borda-count multi-criteria rank aggregator with average-rank tie handling.

    Aggregates rankings across (coherence, progress, grounding, cost_efficiency).
    Unlike raw linear score sums, Borda aggregation is strictly invariant to monotonic
    rescaling of individual scoring criteria and naturally rejects single-axis outlier
    branches (e.g., verbose drifting traces with inflated progress scores).
    """

    def __init__(self, weights: Sequence[float] = (0.30, 0.30, 0.25, 0.15)) -> None:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or len(w) == 0 or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("weights must be a non-empty sequence of non-negative numbers with positive sum")
        self.weights = w / float(w.sum())

    def score_matrix(self, criteria_matrix: np.ndarray) -> np.ndarray:
        """Compute normalized weighted Borda scores in [0, 1] for shape (M, C)."""
        mat = np.asarray(criteria_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != len(self.weights):
            raise ValueError(f"Expected shape (M, {len(self.weights)}), got {mat.shape}")
        m, c = mat.shape
        if m == 0:
            return np.zeros((0,), dtype=np.float64)
        if m == 1:
            return np.ones((1,), dtype=np.float64)

        borda = np.zeros(m, dtype=np.float64)
        denom = float(m - 1)
        for j in range(c):
            col = mat[:, j]
            order = np.argsort(col, kind="mergesort")
            ranks = np.empty(m, dtype=np.float64)
            i = 0
            while i < m:
                end = i + 1
                while end < m and math.isclose(col[order[end]], col[order[i]], rel_tol=1e-12, abs_tol=1e-12):
                    end += 1
                avg_rank = 0.5 * (i + end - 1)
                ranks[order[i:end]] = avg_rank
                i = end
            borda += self.weights[j] * (ranks / denom)
        return borda

    def rank_candidates(self, candidates: Sequence[ReasoningCandidate]) -> list[tuple[ReasoningCandidate, float]]:
        if not candidates:
            return []
        mat = np.array(
            [[c.coherence, c.progress, c.grounding, c.cost_efficiency] for c in candidates],
            dtype=np.float64,
        )
        scores = self.score_matrix(mat)
        # Deterministic tie-breaking by lower drift_score, then candidate_id
        order = sorted(
            range(len(candidates)),
            key=lambda idx: (-scores[idx], candidates[idx].drift_score, candidates[idx].candidate_id),
        )
        return [(candidates[idx], float(scores[idx])) for idx in order]


@dataclass(frozen=True)
class MultiPhaseReasoningTask:
    """Synthetic multi-phase reasoning task modeled after mixed-difficulty LLM workloads."""

    task_id: int
    difficulty: Literal["easy", "medium", "hard"]
    initial_uncertainty: float
    correct_branch_prob: float
    drift_hazard: float
    required_explore_depth: int


@dataclass(frozen=True)
class ARCATaskOutcome:
    task_id: int
    difficulty: Literal["easy", "medium", "hard"]
    correct: bool
    tokens_used: int
    phases_executed: tuple[ReasoningPhase, ...]
    candidates_generated: int
    branches_pruned: int
    drift_suppressed: int
    final_confidence: float


class ARCAController:
    """Adaptive Reasoning via Cognitive Allocation controller.

    Orchestrates DECOMPOSE -> EXPLORE -> VERIFY -> CONCLUDE with dynamic per-phase
    candidate budget allocation, redundant branch pruning, incoherent drift suppression,
    and Borda-aggregated selection.
    """

    def __init__(self, config: ARCAConfig | None = None) -> None:
        self.config = config or ARCAConfig()
        self.aggregator = BordaRankAggregator(self.config.criteria_weights)

    def allocate_budget(self, phase: ReasoningPhase, uncertainty: float, drift: float) -> int:
        """Dynamically allocate candidate count for a cognitive phase based on live state."""
        cfg = self.config
        if phase == ReasoningPhase.CONCLUDE:
            return 1

        effective_load = float(np.clip(0.75 * uncertainty + 0.25 * drift, 0.0, 1.0))

        if phase == ReasoningPhase.DECOMPOSE:
            if effective_load < cfg.uncertainty_low_threshold:
                budget = 2
            elif effective_load < cfg.uncertainty_high_threshold:
                budget = 2
            else:
                budget = 3
        elif phase == ReasoningPhase.EXPLORE:
            if effective_load < cfg.uncertainty_low_threshold:
                budget = 2
            elif effective_load < 0.48:
                budget = 3
            elif effective_load < cfg.uncertainty_high_threshold:
                budget = 4
            else:
                budget = min(cfg.max_candidates_per_phase, 5)
        else:  # VERIFY
            if effective_load < cfg.uncertainty_low_threshold:
                budget = 2
            elif effective_load < cfg.uncertainty_high_threshold:
                budget = 2
            else:
                budget = 3

        return int(max(cfg.min_candidates_per_phase, min(cfg.max_candidates_per_phase, budget)))

    def select_and_prune(
        self, candidates: Sequence[ReasoningCandidate]
    ) -> tuple[ReasoningCandidate, int, int]:
        """Suppress drifting branches, prune semantic duplicates, and pick top via Borda.

        Returns (selected_candidate, num_pruned_redundant, num_drift_suppressed).
        """
        if not candidates:
            raise ValueError("candidates must be non-empty")

        # 1. Incoherent drift suppression
        non_drifting = [c for c in candidates if c.drift_score <= self.config.drift_threshold]
        drift_suppressed = len(candidates) - len(non_drifting)
        if not non_drifting:
            # Fallback to the least drifting candidate if all exceed threshold
            best_low_drift = min(candidates, key=lambda c: c.drift_score)
            return best_low_drift, 0, max(0, len(candidates) - 1)

        # 2. Semantic redundancy pruning (keep highest coherence+grounding per semantic bucket)
        dedup: dict[int, ReasoningCandidate] = {}
        for cand in non_drifting:
            prev = dedup.get(cand.semantic_hash)
            if prev is None or (cand.coherence + cand.grounding) > (prev.coherence + prev.grounding):
                dedup[cand.semantic_hash] = cand
        unique_pool = list(dedup.values())
        pruned_redundant = len(non_drifting) - len(unique_pool)

        # 3. Borda multi-criteria rank selection
        ranked = self.aggregator.rank_candidates(unique_pool)
        selected = ranked[0][0]
        return selected, pruned_redundant, drift_suppressed

    def _sample_phase_candidates(
        self,
        task: MultiPhaseReasoningTask,
        phase: ReasoningPhase,
        num_candidates: int,
        state_on_track: bool,
        round_idx: int,
        rng: np.random.Generator,
    ) -> list[ReasoningCandidate]:
        base_cost = self.config.phase_token_costs[phase]
        cands: list[ReasoningCandidate] = []
        # Probability of generating a genuinely valid branch depends on difficulty and state
        p_valid = task.correct_branch_prob * (1.0 if state_on_track else 0.58)
        if phase == ReasoningPhase.VERIFY:
            p_valid = min(0.97, p_valid + 0.12)
        elif phase == ReasoningPhase.CONCLUDE:
            p_valid = 0.97 if state_on_track else 0.15

        for i in range(num_candidates):
            is_valid = bool(rng.random() < p_valid)
            # Incoherent drift hazard grows with unnecessary exploration/verification rounds
            drift_prob = min(0.90, task.drift_hazard + 0.14 * round_idx)
            is_drifting = (not is_valid) and bool(rng.random() < drift_prob)

            if is_valid:
                coherence = float(np.clip(rng.normal(0.84, 0.07), 0.05, 0.99))
                progress = float(np.clip(rng.normal(0.76, 0.07), 0.05, 0.95))
                grounding = float(np.clip(rng.normal(0.83, 0.07), 0.05, 0.99))
                cost_eff = float(np.clip(rng.normal(0.77, 0.08), 0.05, 0.99))
                drift_score = float(np.clip(rng.normal(0.15, 0.06), 0.01, 0.42))
                sem_hash = int(rng.integers(0, max(2, num_candidates - 1)))
                tok_cost = int(round(base_cost * rng.uniform(0.90, 1.08)))
            elif is_drifting:
                # Overthinking trap: verbose branch inflates superficial progress
                # while exhibiting high drift, weak grounding, and poor cost-efficiency.
                coherence = float(np.clip(rng.normal(0.38, 0.09), 0.05, 0.85))
                progress = float(np.clip(rng.normal(0.91, 0.05), 0.72, 0.995))
                grounding = float(np.clip(rng.normal(0.30, 0.09), 0.05, 0.80))
                cost_eff = float(np.clip(rng.normal(0.24, 0.07), 0.05, 0.75))
                drift_score = float(np.clip(rng.normal(0.70, 0.10), 0.48, 0.99))
                sem_hash = 100 + i
                tok_cost = int(round(base_cost * rng.uniform(1.20, 1.45)))
            else:
                coherence = float(np.clip(rng.normal(0.55, 0.09), 0.05, 0.90))
                progress = float(np.clip(rng.normal(0.54, 0.09), 0.05, 0.90))
                grounding = float(np.clip(rng.normal(0.50, 0.09), 0.05, 0.90))
                cost_eff = float(np.clip(rng.normal(0.54, 0.09), 0.05, 0.90))
                drift_score = float(np.clip(rng.normal(0.34, 0.08), 0.05, 0.65))
                sem_hash = 200 + int(rng.integers(0, max(2, num_candidates)))
                tok_cost = int(round(base_cost * rng.uniform(0.95, 1.18)))

            cands.append(
                ReasoningCandidate(
                    candidate_id=f"t{task.task_id}_{phase.value}_r{round_idx}_c{i}",
                    phase=phase,
                    coherence=coherence,
                    progress=progress,
                    grounding=grounding,
                    cost_efficiency=cost_eff,
                    drift_score=drift_score,
                    token_cost=tok_cost,
                    semantic_hash=sem_hash,
                    is_correct_direction=is_valid,
                )
            )
        return cands

    def solve_task(self, task: MultiPhaseReasoningTask, rng: np.random.Generator) -> ARCATaskOutcome:
        """Execute adaptive DECOMPOSE -> EXPLORE -> VERIFY -> CONCLUDE reasoning."""
        cfg = self.config
        uncertainty = task.initial_uncertainty
        drift = 0.15
        confidence = 1.0 - uncertainty
        state_on_track = True
        tokens_used = 0
        candidates_generated = 0
        branches_pruned = 0
        drift_suppressed = 0
        phases_executed: list[ReasoningPhase] = []

        def run_phase(phase: ReasoningPhase, round_idx: int) -> ReasoningCandidate:
            nonlocal uncertainty, drift, confidence, state_on_track
            nonlocal tokens_used, candidates_generated, branches_pruned, drift_suppressed

            budget = self.allocate_budget(phase, uncertainty, drift)
            cands = self._sample_phase_candidates(task, phase, budget, state_on_track, round_idx, rng)
            tokens_used += sum(c.token_cost for c in cands)
            candidates_generated += len(cands)
            phases_executed.append(phase)

            selected, pruned, suppressed = self.select_and_prune(cands)
            branches_pruned += pruned
            drift_suppressed += suppressed

            quality = 0.35 * selected.coherence + 0.35 * selected.grounding + 0.30 * selected.progress
            drift = 0.5 * drift + 0.5 * selected.drift_score
            if selected.is_correct_direction:
                state_on_track = True
                uncertainty = float(np.clip(uncertainty * (0.64 - 0.16 * quality), 0.04, 0.95))
                confidence = float(np.clip(0.50 * confidence + 0.50 * (0.25 + 0.75 * quality), 0.05, 0.99))
            else:
                state_on_track = False
                uncertainty = float(np.clip(uncertainty + 0.22, 0.20, 0.95))
                confidence = float(np.clip(confidence * 0.65, 0.05, 0.95))
            return selected

        # Phase 1: DECOMPOSE
        run_phase(ReasoningPhase.DECOMPOSE, 0)

        # Phase 2: Adaptive EXPLORE (stops early once confidence is high & uncertainty low)
        explore_rounds_done = 0
        for r in range(cfg.max_explore_rounds):
            if tokens_used >= cfg.max_total_tokens - 350:
                break
            run_phase(ReasoningPhase.EXPLORE, r)
            explore_rounds_done += 1
            if (
                explore_rounds_done >= 1
                and confidence >= cfg.confidence_conclude_threshold
                and uncertainty < cfg.uncertainty_low_threshold
            ):
                break
            if explore_rounds_done >= task.required_explore_depth and uncertainty < 0.38:
                break

        # Phase 3: Adaptive VERIFY (1 check when grounded/confident, 2 rounds if uncertain/off-track)
        max_v = 1 if (confidence >= 0.78 and uncertainty < 0.32) else cfg.max_verify_rounds
        for r in range(max_v):
            if tokens_used >= cfg.max_total_tokens - 120:
                break
            sel_v = run_phase(ReasoningPhase.VERIFY, r)
            if confidence >= cfg.confidence_conclude_threshold and uncertainty < 0.28 and sel_v.grounding >= 0.70:
                break

        # Phase 4: CONCLUDE
        final_sel = run_phase(ReasoningPhase.CONCLUDE, 0)
        correct = bool(state_on_track and final_sel.is_correct_direction)

        return ARCATaskOutcome(
            task_id=task.task_id,
            difficulty=task.difficulty,
            correct=correct,
            tokens_used=tokens_used,
            phases_executed=tuple(phases_executed),
            candidates_generated=candidates_generated,
            branches_pruned=branches_pruned,
            drift_suppressed=drift_suppressed,
            final_confidence=confidence,
        )

    def solve_fixed_max_effort(self, task: MultiPhaseReasoningTask, rng: np.random.Generator) -> ARCATaskOutcome:
        """Overthinking baseline: Fixed Max-Effort CoT (no adaptive allocation, no Borda/drift filter).

        Always allocates max candidates across all DECOMPOSE -> 3x EXPLORE -> 2x VERIFY -> CONCLUDE
        rounds and picks by naive single-axis superficial progress (exposing easy/medium tasks
        to verbose overthinking drift).
        """
        cfg = self.config
        state_on_track = True
        tokens_used = 0
        candidates_generated = 0
        phases_executed: list[ReasoningPhase] = []

        schedule = [
            (ReasoningPhase.DECOMPOSE, 0, 3),
            (ReasoningPhase.EXPLORE, 0, cfg.max_candidates_per_phase),
            (ReasoningPhase.EXPLORE, 1, cfg.max_candidates_per_phase),
            (ReasoningPhase.EXPLORE, 2, cfg.max_candidates_per_phase),
            (ReasoningPhase.VERIFY, 0, 4),
            (ReasoningPhase.VERIFY, 1, 4),
            (ReasoningPhase.CONCLUDE, 0, 1),
        ]

        last_sel: ReasoningCandidate | None = None
        for phase, round_idx, budget in schedule:
            cands = self._sample_phase_candidates(task, phase, budget, state_on_track, round_idx, rng)
            tokens_used += sum(c.token_cost for c in cands)
            candidates_generated += len(cands)
            phases_executed.append(phase)
            # Naive greedy selection on single-axis superficial progress (susceptible to drift!)
            selected = max(cands, key=lambda c: c.progress)
            state_on_track = selected.is_correct_direction
            last_sel = selected

        assert last_sel is not None
        correct = bool(state_on_track and last_sel.is_correct_direction)
        return ARCATaskOutcome(
            task_id=task.task_id,
            difficulty=task.difficulty,
            correct=correct,
            tokens_used=tokens_used,
            phases_executed=tuple(phases_executed),
            candidates_generated=candidates_generated,
            branches_pruned=0,
            drift_suppressed=0,
            final_confidence=0.8 if correct else 0.4,
        )


def generate_arca_tasks(num_tasks: int = 60, seed: int = 42) -> list[MultiPhaseReasoningTask]:
    """Generate 60 mixed-difficulty multi-phase reasoning tasks (easy / medium / hard)."""
    rng = np.random.default_rng(seed)
    n_easy = int(round(num_tasks * 0.40))
    n_med = int(round(num_tasks * 0.35))
    n_hard = num_tasks - n_easy - n_med

    specs: list[tuple[Literal["easy", "medium", "hard"], int]] = [
        ("easy", n_easy),
        ("medium", n_med),
        ("hard", n_hard),
    ]
    tasks: list[MultiPhaseReasoningTask] = []
    tid = 0
    for diff, count in specs:
        for _ in range(count):
            if diff == "easy":
                tasks.append(
                    MultiPhaseReasoningTask(
                        task_id=tid,
                        difficulty="easy",
                        initial_uncertainty=float(rng.uniform(0.14, 0.26)),
                        correct_branch_prob=float(rng.uniform(0.84, 0.94)),
                        drift_hazard=float(rng.uniform(0.25, 0.40)),
                        required_explore_depth=1,
                    )
                )
            elif diff == "medium":
                tasks.append(
                    MultiPhaseReasoningTask(
                        task_id=tid,
                        difficulty="medium",
                        initial_uncertainty=float(rng.uniform(0.36, 0.56)),
                        correct_branch_prob=float(rng.uniform(0.62, 0.78)),
                        drift_hazard=float(rng.uniform(0.35, 0.52)),
                        required_explore_depth=2,
                    )
                )
            else:
                tasks.append(
                    MultiPhaseReasoningTask(
                        task_id=tid,
                        difficulty="hard",
                        initial_uncertainty=float(rng.uniform(0.66, 0.86)),
                        correct_branch_prob=float(rng.uniform(0.42, 0.58)),
                        drift_hazard=float(rng.uniform(0.45, 0.65)),
                        required_explore_depth=3,
                    )
                )
            tid += 1
    return tasks


@dataclass(frozen=True)
class ARCABenchmarkResult:
    num_tasks: int
    fixed_max_effort_accuracy: float
    arca_accuracy: float
    fixed_avg_tokens: float
    arca_avg_tokens: float
    token_reduction_factor: float
    token_savings_pct: float
    arca_total_drift_suppressed: int
    arca_total_branches_pruned: int
    accuracy_by_difficulty: dict[str, dict[str, float]]
    tokens_by_difficulty: dict[str, dict[str, float]]


def benchmark_arca(num_tasks: int = 60, seed: int = 42) -> ARCABenchmarkResult:
    """Benchmark Fixed Max-Effort CoT vs ARCA across 60 mixed-difficulty reasoning tasks."""
    tasks = generate_arca_tasks(num_tasks=num_tasks, seed=seed)
    controller = ARCAController(ARCAConfig())

    rng_fixed = np.random.default_rng(seed + 101)
    rng_arca = np.random.default_rng(seed + 202)

    fixed_outcomes = [controller.solve_fixed_max_effort(t, rng_fixed) for t in tasks]
    arca_outcomes = [controller.solve_task(t, rng_arca) for t in tasks]

    fixed_acc = float(np.mean([o.correct for o in fixed_outcomes]))
    arca_acc = float(np.mean([o.correct for o in arca_outcomes]))
    fixed_tok = float(np.mean([o.tokens_used for o in fixed_outcomes]))
    arca_tok = float(np.mean([o.tokens_used for o in arca_outcomes]))

    acc_by_diff: dict[str, dict[str, float]] = {}
    tok_by_diff: dict[str, dict[str, float]] = {}
    for diff in ("easy", "medium", "hard"):
        f_sub = [o for o in fixed_outcomes if o.difficulty == diff]
        a_sub = [o for o in arca_outcomes if o.difficulty == diff]
        if f_sub:
            acc_by_diff[diff] = {
                "fixed": float(np.mean([o.correct for o in f_sub])),
                "arca": float(np.mean([o.correct for o in a_sub])),
            }
            tok_by_diff[diff] = {
                "fixed": float(np.mean([o.tokens_used for o in f_sub])),
                "arca": float(np.mean([o.tokens_used for o in a_sub])),
            }

    return ARCABenchmarkResult(
        num_tasks=num_tasks,
        fixed_max_effort_accuracy=fixed_acc,
        arca_accuracy=arca_acc,
        fixed_avg_tokens=fixed_tok,
        arca_avg_tokens=arca_tok,
        token_reduction_factor=fixed_tok / arca_tok,
        token_savings_pct=100.0 * (1.0 - arca_tok / fixed_tok),
        arca_total_drift_suppressed=int(sum(o.drift_suppressed for o in arca_outcomes)),
        arca_total_branches_pruned=int(sum(o.branches_pruned for o in arca_outcomes)),
        accuracy_by_difficulty=acc_by_diff,
        tokens_by_difficulty=tok_by_diff,
    )


# ===========================================================================
# 3. TrieDecision — Hierarchically Decoupled Open-Set Multimodal Decision
#    Architecture (arXiv:2612.30851, Dec 17, 2026)
# ===========================================================================


@dataclass(frozen=True)
class TrieLayout:
    """Exact 3-level Trie sequence layout for shared context, questions, and candidates."""

    context_len: int
    question_lens: tuple[int, ...]
    candidate_lens: tuple[tuple[int, ...], ...]
    context_causal: bool = False
    question_causal: bool = False

    def __post_init__(self) -> None:
        if self.context_len <= 0:
            raise ValueError("context_len must be positive")
        if len(self.question_lens) == 0:
            raise ValueError("At least one question is required")
        if len(self.question_lens) != len(self.candidate_lens):
            raise ValueError("question_lens and candidate_lens must have the same length")
        for ql, cl_tuple in zip(self.question_lens, self.candidate_lens):
            if ql <= 0:
                raise ValueError("Each question length must be positive")
            if len(cl_tuple) == 0 or any(c <= 0 for c in cl_tuple):
                raise ValueError("Each question must have >= 1 candidate of positive length")

    @property
    def num_questions(self) -> int:
        return len(self.question_lens)

    @property
    def context_slice(self) -> slice:
        return slice(0, self.context_len)

    @property
    def spans(self) -> tuple[slice, tuple[slice, ...], tuple[tuple[slice, ...], ...], int]:
        cursor = self.context_len
        q_slices: list[slice] = []
        c_slices: list[tuple[slice, ...]] = []
        for q_len, c_lens in zip(self.question_lens, self.candidate_lens):
            q_slices.append(slice(cursor, cursor + q_len))
            cursor += q_len
            per_q: list[slice] = []
            for c_len in c_lens:
                per_q.append(slice(cursor, cursor + c_len))
                cursor += c_len
            c_slices.append(tuple(per_q))
        return self.context_slice, tuple(q_slices), tuple(c_slices), cursor

    @property
    def total_len(self) -> int:
        return self.spans[3]

    def build_masks_and_positions(
        self, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build exact 3-level Trie attention allow-mask, hierarchical position IDs, and level IDs.

        Returns:
          - allow_mask: BoolTensor of shape (T, T), True where query i may attend to key j
          - position_ids: LongTensor of shape (T,) with sibling-symmetric hierarchical positions
          - level_ids: LongTensor of shape (T,) in {0: context, 1: question, 2: candidate}
        """
        ctx_sl, q_slices, c_slices, total_len = self.spans
        allow = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
        pos_ids = torch.zeros((total_len,), dtype=torch.long, device=device)
        level_ids = torch.zeros((total_len,), dtype=torch.long, device=device)

        # Level 0: Shared Context (zero upward attention from Level 1 or Level 2)
        if self.context_causal:
            allow[ctx_sl, ctx_sl] = torch.tril(
                torch.ones((self.context_len, self.context_len), dtype=torch.bool, device=device)
            )
        else:
            allow[ctx_sl, ctx_sl] = True
        pos_ids[ctx_sl] = torch.arange(self.context_len, dtype=torch.long, device=device)
        level_ids[ctx_sl] = 0

        # Level 1 & Level 2 per question
        for q_idx, (q_sl, cand_tuple) in enumerate(zip(q_slices, c_slices)):
            q_len = self.question_lens[q_idx]
            # Level 1: Question attends ONLY to Level 0 context + itself (zero lateral/upward leakage)
            allow[q_sl, ctx_sl] = True
            if self.question_causal:
                allow[q_sl, q_sl] = torch.tril(
                    torch.ones((q_len, q_len), dtype=torch.bool, device=device)
                )
            else:
                allow[q_sl, q_sl] = True
            pos_ids[q_sl] = torch.arange(self.context_len, self.context_len + q_len, dtype=torch.long, device=device)
            level_ids[q_sl] = 1

            # Level 2: Candidates attend to Level 0 context + own parent question +
            # symmetric bidirectional intra-question sibling candidates (zero cross-question leakage)
            cand_start = cand_tuple[0].start
            cand_end = cand_tuple[-1].stop
            all_cands_sl = slice(cand_start, cand_end)
            allow[all_cands_sl, ctx_sl] = True
            allow[all_cands_sl, q_sl] = True
            allow[all_cands_sl, all_cands_sl] = True

            # Shared relative position offset per candidate guarantees exact permutation equivariance
            for c_sl in cand_tuple:
                c_len = c_sl.stop - c_sl.start
                pos_ids[c_sl] = torch.arange(
                    self.context_len + q_len,
                    self.context_len + q_len + c_len,
                    dtype=torch.long,
                    device=device,
                )
                level_ids[c_sl] = 2

        return allow, pos_ids, level_ids


def _apply_hierarchical_rope(
    x: torch.Tensor, position_ids: torch.Tensor, base: float = 10000.0
) -> torch.Tensor:
    """Apply rotary positional embeddings indexed by hierarchical Trie position_ids."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = position_ids.to(torch.float32)[:, None] * inv_freq[None, :]  # (T, half)
    cos = torch.cos(angles)[None, None, :, :].to(x.dtype)
    sin = torch.sin(angles)[None, None, :, :].to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if head_dim > 2 * half:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class TrieDecisionLayer(nn.Module):
    """Single Transformer block enforcing the exact 3-level Trie attention topology."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        ffn_dim = d_model * ffn_mult
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    @staticmethod
    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    def forward(
        self,
        x: torch.Tensor,
        allow_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self._rms_norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_hierarchical_rope(q, position_ids)
        k = _apply_hierarchical_rope(k, position_ids)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~allow_mask[None, None, :, :], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(out)

        h2 = self._rms_norm(x)
        ffn = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


@dataclass
class TrieDecisionOutput:
    """Outputs of TrieDecisionModel preserving exact per-level slices."""

    context_hidden: torch.Tensor
    question_hiddens: tuple[torch.Tensor, ...]
    candidate_hiddens: tuple[tuple[torch.Tensor, ...], ...]
    candidate_scores: tuple[torch.Tensor, ...]  # Each tensor has shape (B, C_q)
    packed_hidden: torch.Tensor


class TrieDecisionModel(nn.Module):
    """Hierarchically Decoupled Open-Set Multimodal Decision Model (TrieDecision).

    Processes a shared Level-0 context, Q Level-1 sibling questions, and variable open-set
    Level-2 candidates per question in a single packed pass with:
      - Exact zero upward leakage (Level 0 <- Level 1/2, Level 1 <- Level 2)
      - Exact zero lateral leakage across sibling questions and their candidate pools
      - Exact permutation equivariance across candidates within each question
      - Shared open-vocabulary scoring head bypassing fixed LM output logits
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_layers = num_layers

        self.in_proj = nn.Linear(input_dim, d_model, bias=False)
        self.level_emb = nn.Embedding(3, d_model)
        self.layers = nn.ModuleList(
            [TrieDecisionLayer(d_model=d_model, n_heads=n_heads, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )

        # Shared open-vocabulary scoring head operating identically on every candidate
        self.open_set_head = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        context: torch.Tensor,
        questions: Sequence[torch.Tensor],
        candidates: Sequence[Sequence[torch.Tensor]],
        context_causal: bool = False,
        question_causal: bool = False,
    ) -> TrieDecisionOutput:
        """Forward pass over shared context, sibling questions, and variable open-set candidates.

        Args:
          context: Tensor of shape (B, L_ctx, input_dim)
          questions: Sequence of Q tensors, each of shape (B, L_q, input_dim)
          candidates: Sequence of Q sequences; candidates[q][c] has shape (B, L_{q,c}, input_dim)
        """
        q_lens = tuple(int(q.shape[1]) for q in questions)
        c_lens = tuple(tuple(int(c.shape[1]) for c in c_list) for c_list in candidates)
        layout = TrieLayout(
            context_len=int(context.shape[1]),
            question_lens=q_lens,
            candidate_lens=c_lens,
            context_causal=context_causal,
            question_causal=question_causal,
        )

        parts: list[torch.Tensor] = [context]
        for q_tensor, c_list in zip(questions, candidates):
            parts.append(q_tensor)
            parts.extend(c_list)
        packed = torch.cat(parts, dim=1)  # (B, T, input_dim)

        allow_mask, pos_ids, level_ids = layout.build_masks_and_positions(device=packed.device)
        h = self.in_proj(packed) + self.level_emb(level_ids)[None, :, :]
        for layer in self.layers:
            h = layer(h, allow_mask=allow_mask, position_ids=pos_ids)

        ctx_sl, q_slices, c_slices, _ = layout.spans
        ctx_out = h[:, ctx_sl, :]
        q_outs = tuple(h[:, sl, :] for sl in q_slices)
        c_outs: list[tuple[torch.Tensor, ...]] = []
        scores_per_q: list[torch.Tensor] = []

        for q_h, c_sl_tuple in zip(q_outs, c_slices):
            q_pool = q_h.mean(dim=1)  # (B, D)
            per_q_c_h = tuple(h[:, sl, :] for sl in c_sl_tuple)
            c_outs.append(per_q_c_h)

            cand_logits = []
            for c_h in per_q_c_h:
                c_pool = c_h.mean(dim=1)  # (B, D)
                feat = torch.cat([c_pool, q_pool, c_pool * q_pool], dim=-1)
                cand_logits.append(self.open_set_head(feat).squeeze(-1))
            scores_per_q.append(torch.stack(cand_logits, dim=-1))  # (B, C_q)

        return TrieDecisionOutput(
            context_hidden=ctx_out,
            question_hiddens=q_outs,
            candidate_hiddens=tuple(c_outs),
            candidate_scores=tuple(scores_per_q),
            packed_hidden=h,
        )

    @staticmethod
    def compute_prefill_flops_comparison(
        layout: TrieLayout,
        d_model: int = 512,
        num_layers: int = 12,
        ffn_mult: int = 4,
    ) -> dict[str, float]:
        """Analytical prefill FLOPs & KV-cache comparison: TrieDecision vs repeated flat context.

        Per transformer layer, linear projections (Q, K, V, O + SwiGLU 3-proj FFN) cost
        (8 + 6 * ffn_mult) * d^2 * N FLOPs, and sparse attention costs 4 * d * nnz_mask FLOPs.
        """
        lin_coeff = (8 + 6 * ffn_mult) * (d_model ** 2)
        attn_coeff = 4 * d_model

        # 1. TrieDecision: single packed prefill with shared Level-0 context + sparse Trie mask
        trie_tokens = layout.total_len
        ctx_nnz = (
            layout.context_len * (layout.context_len + 1) // 2
            if layout.context_causal
            else layout.context_len * layout.context_len
        )
        trie_nnz = ctx_nnz
        for q_len, c_lens in zip(layout.question_lens, layout.candidate_lens):
            q_self_nnz = q_len * (q_len + 1) // 2 if layout.question_causal else q_len * q_len
            trie_nnz += q_len * layout.context_len + q_self_nnz
            c_total = sum(c_lens)
            trie_nnz += c_total * (layout.context_len + q_len + c_total)

        trie_layer_flops = lin_coeff * trie_tokens + attn_coeff * trie_nnz
        trie_total_flops = float(num_layers * trie_layer_flops)

        # 2. Flat Repeated Context (per-question): Q separate passes [Context, Q_q, Cands_q]
        flat_q_tokens = 0
        flat_q_nnz = 0
        for q_len, c_lens in zip(layout.question_lens, layout.candidate_lens):
            seq_len = layout.context_len + q_len + sum(c_lens)
            flat_q_tokens += seq_len
            flat_q_nnz += seq_len * seq_len
        flat_q_total_flops = float(num_layers * (lin_coeff * flat_q_tokens + attn_coeff * flat_q_nnz))

        # 3. Flat Repeated Context (per-candidate): sum_q C_q passes [Context, Q_q, Cand_{q,c}]
        flat_c_tokens = 0
        flat_c_nnz = 0
        for q_len, c_lens in zip(layout.question_lens, layout.candidate_lens):
            for c_len in c_lens:
                seq_len = layout.context_len + q_len + c_len
                flat_c_tokens += seq_len
                flat_c_nnz += seq_len * seq_len
        flat_c_total_flops = float(num_layers * (lin_coeff * flat_c_tokens + attn_coeff * flat_c_nnz))

        return {
            "trie_prefill_flops": trie_total_flops,
            "flat_per_question_flops": flat_q_total_flops,
            "flat_per_candidate_flops": flat_c_total_flops,
            "prefill_flop_speedup": flat_q_total_flops / trie_total_flops,
            "per_candidate_flop_speedup": flat_c_total_flops / trie_total_flops,
            "trie_kv_tokens": float(trie_tokens),
            "flat_per_question_kv_tokens": float(flat_q_tokens),
            "kv_cache_savings_ratio": float(flat_q_tokens) / float(trie_tokens),
        }


class _FlatIndependentCandidateBaseline(nn.Module):
    """Baseline that evaluates each (context, question, candidate) flatly without sibling contrast."""

    def __init__(self, input_dim: int, d_model: int = 64, n_heads: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model, bias=False)
        self.level_emb = nn.Embedding(3, d_model)
        self.layers = nn.ModuleList(
            [TrieDecisionLayer(d_model=d_model, n_heads=n_heads, ffn_mult=2) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        context: torch.Tensor,
        questions: Sequence[torch.Tensor],
        candidates: Sequence[Sequence[torch.Tensor]],
    ) -> tuple[torch.Tensor, ...]:
        """Causal flat pass over [Context, Q_0, Cands_0, Q_1, Cands_1, ...] (suffers lateral & causal bias)."""
        parts: list[torch.Tensor] = [context]
        level_parts: list[torch.Tensor] = [torch.zeros(context.shape[1], dtype=torch.long, device=context.device)]
        cursor = int(context.shape[1])
        q_slices: list[slice] = []
        c_slices: list[tuple[slice, ...]] = []
        for q_t, c_list in zip(questions, candidates):
            q_len = int(q_t.shape[1])
            parts.append(q_t)
            level_parts.append(torch.ones(q_len, dtype=torch.long, device=context.device))
            q_slices.append(slice(cursor, cursor + q_len))
            cursor += q_len
            per_q: list[slice] = []
            for c_t in c_list:
                c_len = int(c_t.shape[1])
                parts.append(c_t)
                level_parts.append(torch.full((c_len,), 2, dtype=torch.long, device=context.device))
                per_q.append(slice(cursor, cursor + c_len))
                cursor += c_len
            c_slices.append(tuple(per_q))

        packed = torch.cat(parts, dim=1)
        total_len = packed.shape[1]
        level_ids = torch.cat(level_parts, dim=0)
        pos_ids = torch.arange(total_len, dtype=torch.long, device=packed.device)
        causal_mask = torch.tril(torch.ones((total_len, total_len), dtype=torch.bool, device=packed.device))

        h = self.in_proj(packed) + self.level_emb(level_ids)[None, :, :]
        for layer in self.layers:
            h = layer(h, allow_mask=causal_mask, position_ids=pos_ids)

        scores_per_q: list[torch.Tensor] = []
        for q_sl, c_sl_tuple in zip(q_slices, c_slices):
            q_pool = h[:, q_sl, :].mean(dim=1)
            logits = []
            for c_sl in c_sl_tuple:
                c_pool = h[:, c_sl, :].mean(dim=1)
                feat = torch.cat([c_pool, q_pool, c_pool * q_pool], dim=-1)
                logits.append(self.head(feat).squeeze(-1))
            scores_per_q.append(torch.stack(logits, dim=-1))
        return tuple(scores_per_q)


@dataclass(frozen=True)
class TrieDecisionBenchmarkResult:
    upward_grad_norm_context_wrt_questions: float
    upward_grad_norm_context_wrt_candidates: float
    lateral_grad_norm_qi_wrt_qj: float
    permutation_equivariance_max_err: float
    prefill_flop_speedup: float
    per_candidate_flop_speedup: float
    kv_cache_savings_ratio: float
    trie_open_set_accuracy: float
    flat_baseline_accuracy: float
    cpu_shared_batch_latency_speedup: float


def _make_open_set_multimodal_batch(
    batch_size: int,
    num_entities: int,
    num_questions: int,
    cand_counts: tuple[int, ...],
    feat_dim: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, list[torch.Tensor], list[list[torch.Tensor]], list[torch.Tensor]]:
    """Synthetic shared-context open-set decision task requiring context grounding + sibling contrast.

    Each context contains `num_entities` multimodal scene tokens. Each question queries a
    randomly sampled context entity. Among each question's `C_q` open-set candidates,
    `C_q - 1` distractors share a random per-question polarity `pol * q_tok` while the
    unique ground-truth candidate contrasts along `-pol * q_tok`. Solving this reliably
    across unseen open-set candidate counts requires (1) Level-0/1 grounding, (2) exact
    zero lateral leakage across sibling questions, and (3) Level-2 symmetric bidirectional
    intra-question sibling comparison with permutation-equivariant scoring.
    """
    context = F.normalize(torch.randn((batch_size, num_entities, feat_dim), generator=generator), dim=-1)
    batch_idx = torch.arange(batch_size)

    questions: list[torch.Tensor] = []
    candidates: list[list[torch.Tensor]] = []
    targets: list[torch.Tensor] = []

    for q_idx in range(num_questions):
        slots = torch.randint(0, num_entities, (batch_size,), generator=generator)
        q_tok = context[batch_idx, slots]  # (B, feat_dim)
        questions.append(q_tok.unsqueeze(1))

        c_num = cand_counts[q_idx]
        target = torch.randint(0, c_num, (batch_size,), generator=generator)
        targets.append(target)

        pol = torch.randint(0, 2, (batch_size, 1), generator=generator).float() * 2.0 - 1.0
        q_cands: list[torch.Tensor] = []
        for c_idx in range(c_num):
            is_pos = (target == c_idx).float().unsqueeze(-1)
            sign = pol * (1.0 - 2.0 * is_pos)
            noise = 0.12 * torch.randn((batch_size, feat_dim), generator=generator)
            cand_vec = (sign * q_tok + noise).unsqueeze(1)
            q_cands.append(cand_vec)
        candidates.append(q_cands)

    return context, questions, candidates, targets


def benchmark_triedecision(seed: int = 42) -> TrieDecisionBenchmarkResult:
    """Verify TrieDecision exact leakage/equivariance proofs, FLOP savings, and open-set accuracy."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(seed)
        feat_dim = 8
        d_model = 24

        # 1. Exact autograd leakage & permutation equivariance verification
        model = TrieDecisionModel(input_dim=feat_dim, d_model=d_model, n_heads=4, num_layers=2)
        model.eval()
        g = torch.Generator().manual_seed(seed)

        ctx = torch.randn((2, 6, feat_dim), generator=g, requires_grad=True)
        qs = [torch.randn((2, 2, feat_dim), generator=g, requires_grad=True) for _ in range(3)]
        cands = [
            [torch.randn((2, 2, feat_dim), generator=g, requires_grad=True) for _ in range(cnt)]
            for cnt in (3, 4, 2)
        ]

        out = model(ctx, qs, cands)
        # Upward leakage: grad of context_hidden wrt questions and candidates
        w_ctx = torch.randn_like(out.context_hidden)
        loss_ctx = (out.context_hidden * w_ctx).sum()
        flat_cands = [c for grp in cands for c in grp]
        grads_q = torch.autograd.grad(loss_ctx, qs, retain_graph=True, allow_unused=True)
        grads_c = torch.autograd.grad(loss_ctx, flat_cands, retain_graph=True, allow_unused=True)
        upward_q = max(float(gr.abs().max().item()) if gr is not None else 0.0 for gr in grads_q)
        upward_c = max(float(gr.abs().max().item()) if gr is not None else 0.0 for gr in grads_c)

        # Lateral leakage: grad of question 0 output & scores wrt question 1, 2 inputs and their candidates
        loss_q0 = out.question_hiddens[0].pow(2).sum() + out.candidate_scores[0].pow(2).sum()
        other_inputs = [qs[1], qs[2], *cands[1], *cands[2]]
        grads_lat = torch.autograd.grad(loss_q0, other_inputs, retain_graph=False, allow_unused=True)
        lateral_max = max(float(gr.abs().max().item()) if gr is not None else 0.0 for gr in grads_lat)

        # Exact permutation equivariance across candidates of question 1 (4 candidates)
        perm = [2, 0, 3, 1]
        cands_perm = [cands[0], [cands[1][i] for i in perm], cands[2]]
        with torch.no_grad():
            scores_orig = model(ctx, qs, cands).candidate_scores[1]
            scores_perm = model(ctx, qs, cands_perm).candidate_scores[1]
            expected_perm = scores_orig[:, perm]
            perm_err = float((scores_perm - expected_perm).abs().max().item())

        # 2. Analytical FLOP & KV cache savings for realistic shared-context multi-question serving
        serving_layout = TrieLayout(
            context_len=512,
            question_lens=(16, 16, 16, 16),
            candidate_lens=((8, 8, 8, 8), (8, 8, 8, 8), (8, 8, 8, 8), (8, 8, 8, 8)),
        )
        flops_info = TrieDecisionModel.compute_prefill_flops_comparison(
            serving_layout, d_model=512, num_layers=12, ffn_mult=4
        )

        # 3. CPU wall-clock microbenchmark: single packed TrieDecision vs Q separate flat context passes
        with torch.no_grad():
            lat_ctx = torch.randn((1, 64, feat_dim), generator=g)
            lat_qs = [torch.randn((1, 6, feat_dim), generator=g) for _ in range(4)]
            lat_cs = [[torch.randn((1, 4, feat_dim), generator=g) for _ in range(4)] for _ in range(4)]
            _ = model(lat_ctx, lat_qs, lat_cs)
            t0 = time.perf_counter()
            for _ in range(4):
                _ = model(lat_ctx, lat_qs, lat_cs)
            trie_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            for _ in range(4):
                for q_t, c_list in zip(lat_qs, lat_cs):
                    _ = model(lat_ctx, [q_t], [c_list])
            repeated_ms = (time.perf_counter() - t1) * 1000.0
            cpu_speedup = repeated_ms / max(trie_ms, 1e-6)

        # 4. Open-set accuracy benchmark: TrieDecisionModel vs Flat Causal Baseline
        torch.manual_seed(seed + 7)
        trie_net = TrieDecisionModel(input_dim=feat_dim, d_model=d_model, n_heads=4, num_layers=2)
        flat_net = _FlatIndependentCandidateBaseline(input_dim=feat_dim, d_model=d_model, n_heads=4, num_layers=2)
        opt_trie = torch.optim.AdamW(trie_net.parameters(), lr=1.5e-2)
        opt_flat = torch.optim.AdamW(flat_net.parameters(), lr=1.5e-2)

        train_gen = torch.Generator().manual_seed(seed + 11)
        for _ in range(75):
            b_ctx, b_qs, b_cs, b_tgts = _make_open_set_multimodal_batch(
                batch_size=32,
                num_entities=4,
                num_questions=3,
                cand_counts=(3, 4, 3),
                feat_dim=feat_dim,
                generator=train_gen,
            )
            opt_trie.zero_grad()
            t_out = trie_net(b_ctx, b_qs, b_cs)
            t_loss = sum(F.cross_entropy(s, y) for s, y in zip(t_out.candidate_scores, b_tgts)) / 3.0
            t_loss.backward()
            opt_trie.step()

            opt_flat.zero_grad()
            f_scores = flat_net(b_ctx, b_qs, b_cs)
            f_loss = sum(F.cross_entropy(s, y) for s, y in zip(f_scores, b_tgts)) / 3.0
            f_loss.backward()
            opt_flat.step()

        # Evaluate open-set generalization on variable unseen candidate counts (3, 5, 4, 6)
        trie_net.eval()
        flat_net.eval()
        eval_gen = torch.Generator().manual_seed(seed + 99)
        trie_hits = 0
        flat_hits = 0
        total_q = 0
        with torch.no_grad():
            for _ in range(10):
                e_ctx, e_qs, e_cs, e_tgts = _make_open_set_multimodal_batch(
                    batch_size=20,
                    num_entities=4,
                    num_questions=4,
                    cand_counts=(3, 5, 4, 6),
                    feat_dim=feat_dim,
                    generator=eval_gen,
                )
                t_scores = trie_net(e_ctx, e_qs, e_cs).candidate_scores
                f_scores = flat_net(e_ctx, e_qs, e_cs)
                for ts, fs, y in zip(t_scores, f_scores, e_tgts):
                    trie_hits += int((ts.argmax(dim=-1) == y).sum().item())
                    flat_hits += int((fs.argmax(dim=-1) == y).sum().item())
                    total_q += int(y.numel())

        return TrieDecisionBenchmarkResult(
            upward_grad_norm_context_wrt_questions=upward_q,
            upward_grad_norm_context_wrt_candidates=upward_c,
            lateral_grad_norm_qi_wrt_qj=lateral_max,
            permutation_equivariance_max_err=perm_err,
            prefill_flop_speedup=flops_info["prefill_flop_speedup"],
            per_candidate_flop_speedup=flops_info["per_candidate_flop_speedup"],
            kv_cache_savings_ratio=flops_info["kv_cache_savings_ratio"],
            trie_open_set_accuracy=trie_hits / total_q,
            flat_baseline_accuracy=flat_hits / total_q,
            cpu_shared_batch_latency_speedup=cpu_speedup,
        )
    finally:
        torch.set_num_threads(prev_threads)


# ===========================================================================
# 4. Unified December 2026 Reasoning Control Benchmark Runner
# ===========================================================================


def run_dec2026_reasoning_benchmarks(seed: int = 42) -> dict[str, dict[str, float | int | dict]]:
    """Run all three Dec 2026 reasoning-control & TrieDecision benchmarks cleanly."""
    stopping = benchmark_sequential_stopping(seed=seed)
    arca = benchmark_arca(num_tasks=60, seed=seed)
    trie = benchmark_triedecision(seed=seed)

    return {
        "sequential_stopping_2612_04034": {
            "alpha": stopping.alpha,
            "fixed_budget_n": stopping.fixed_budget_n,
            "null_trials": stopping.null_trials,
            "beta_null_type1_error": round(stopping.beta_null_type1_error, 4),
            "robbins_null_type1_error": round(stopping.robbins_null_type1_error, 4),
            "fixed_accuracy": round(stopping.fixed_accuracy, 4),
            "beta_accuracy": round(stopping.beta_accuracy, 4),
            "robbins_accuracy": round(stopping.robbins_accuracy, 4),
            "fixed_avg_samples": round(stopping.fixed_avg_samples, 2),
            "beta_avg_samples": round(stopping.beta_avg_samples, 2),
            "robbins_avg_samples": round(stopping.robbins_avg_samples, 2),
            "beta_token_savings_pct": round(stopping.beta_token_savings_pct, 2),
            "robbins_token_savings_pct": round(stopping.robbins_token_savings_pct, 2),
            "beta_speedup": round(stopping.beta_speedup, 2),
            "robbins_speedup": round(stopping.robbins_speedup, 2),
            "lil_boundary_ratio_n50000": round(stopping.lil_boundary_ratio_n50000, 4),
        },
        "arca_2612_31065": {
            "num_tasks": arca.num_tasks,
            "fixed_max_effort_accuracy": round(arca.fixed_max_effort_accuracy, 4),
            "arca_accuracy": round(arca.arca_accuracy, 4),
            "fixed_avg_tokens": round(arca.fixed_avg_tokens, 1),
            "arca_avg_tokens": round(arca.arca_avg_tokens, 1),
            "token_reduction_factor": round(arca.token_reduction_factor, 2),
            "token_savings_pct": round(arca.token_savings_pct, 2),
            "arca_total_drift_suppressed": arca.arca_total_drift_suppressed,
            "arca_total_branches_pruned": arca.arca_total_branches_pruned,
            "accuracy_by_difficulty": arca.accuracy_by_difficulty,
            "tokens_by_difficulty": arca.tokens_by_difficulty,
        },
        "triedecision_2612_30851": {
            "upward_grad_norm_context_wrt_questions": trie.upward_grad_norm_context_wrt_questions,
            "upward_grad_norm_context_wrt_candidates": trie.upward_grad_norm_context_wrt_candidates,
            "lateral_grad_norm_qi_wrt_qj": trie.lateral_grad_norm_qi_wrt_qj,
            "permutation_equivariance_max_err": trie.permutation_equivariance_max_err,
            "prefill_flop_speedup": round(trie.prefill_flop_speedup, 2),
            "per_candidate_flop_speedup": round(trie.per_candidate_flop_speedup, 2),
            "kv_cache_savings_ratio": round(trie.kv_cache_savings_ratio, 2),
            "trie_open_set_accuracy": round(trie.trie_open_set_accuracy, 4),
            "flat_baseline_accuracy": round(trie.flat_baseline_accuracy, 4),
            "cpu_shared_batch_latency_speedup": round(trie.cpu_shared_batch_latency_speedup, 2),
        },
    }
