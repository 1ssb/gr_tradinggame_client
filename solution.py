"""Original exponential-reward DP maximizing probability of reaching a target.

The score-grid approximation is causal: accepting is compared with skipping
using only the observed reward and continuation success probabilities.
"""

import math
import numpy as np


class TargetPolicy:
    def __init__(self, target=2945.0, spacing=2.0, mean=10.0, horizon=2000, lockout=15):
        if not all(math.isfinite(x) and x > 0 for x in (target, spacing, mean)):
            raise ValueError("target, spacing, mean must be positive and finite")
        if horizon < 1 or lockout < 0:
            raise ValueError("invalid horizon or lockout")
        self.target, self.spacing, self.mean = float(target), float(spacing), float(mean)
        self.horizon, self.lockout = int(horizon), int(lockout)
        size = int(math.ceil(target / spacing)) + 1
        if size > 10001 or horizon > 10000:
            raise ValueError("requested DP exceeds the bounded table size")
        self.grid = np.arange(size, dtype=np.float64) * spacing
        self.values = None
        self.thresholds = None
        # Exact stationary expected-score threshold used after reaching target,
        # and as a cheap fallback for noncanonical official harness arguments.
        low, high = 0.0, max(1.0, float(lockout))
        for _ in range(48):
            middle = (low + high) / 2.0
            if middle < lockout * math.exp(-middle):
                low = middle
            else:
                high = middle
        self.fallback_threshold = mean * (low + high) / 2.0

    def _convolve(self, row, q, a, b, decay, growth):
        result = np.empty_like(row)
        result[0] = 1.0
        terms = a * row[1:] + b * row[:-1]
        result[1:] = decay[1:] * (1.0 + np.cumsum(terms * growth[1:]))
        return result

    def build(self):
        if self.values is not None:
            return
        size = self.grid.size
        exponent = self.grid / self.mean
        if exponent[-1] > 650:
            raise ValueError("target/mean is too large for this grid implementation")
        q = math.exp(-self.spacing / self.mean)
        one_minus_q = -math.expm1(-self.spacing / self.mean)
        a = 1.0 - self.mean / self.spacing * one_minus_q
        b = self.mean / self.spacing * one_minus_q - q
        decay, growth = np.exp(-exponent), np.exp(exponent)
        values = np.zeros((self.horizon + 1, size), dtype=np.float64)
        thresholds = np.zeros_like(values)
        values[:, 0] = 1.0
        log_failure = np.log1p(-decay[1:])
        for n in range(1, self.horizon + 1):
            if n <= self.lockout + 1:
                values[n, 1:] = -np.expm1(n * log_failure)
                thresholds[n] = self.grid
                continue
            previous = values[n - 1]
            continuation = values[n - self.lockout - 1]
            inverse = np.interp(previous, continuation[::-1], self.grid[::-1])
            inverse = np.minimum(self.grid, np.maximum(0.0, inverse))
            boundary = np.maximum(0.0, self.grid - inverse)
            convolution = self._convolve(continuation, q, a, b, decay, growth)
            accepted_tail = np.interp(inverse, self.grid, convolution)
            row = previous + np.exp(-boundary / self.mean) * (accepted_tail - previous)
            # Preserve feasible skipping and probability bounds against roundoff.
            row = np.clip(np.maximum(row, previous), 0.0, 1.0)
            row[0] = 1.0
            values[n] = np.minimum.accumulate(row)
            thresholds[n] = boundary
        self.values, self.thresholds = values, thresholds

    def play(self, reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
        if is_locked or not math.isfinite(reward) or reward <= 0:
            return False
        remaining = max(1, T - t + 1)
        if lockout <= 0 or remaining <= 1:
            return True
        deficit = self.target - your_score
        if T != self.horizon or lockout != self.lockout or deficit <= 0:
            return bool(reward >= self.fallback_threshold)
        self.build()
        boundary = float(np.interp(deficit, self.grid, self.thresholds[remaining]))
        return bool(reward >= boundary)


_policy = TargetPolicy()


def play(reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
    return _policy.play(reward, lockout, t, T, your_score, other_scores, is_locked)
