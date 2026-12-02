"""Adaptive opportunity cost under an iid, independent-payout working model.

All offers are observed. A fitted Gamma tail regularizes empirical estimates;
its weight vanishes with data. The actual reward law is not assumed known.
"""

import bisect
import math


def _gamma_q(a, x):
    """Regularized upper Gamma, using a series or continued fraction."""
    if not (a > 0.0 and math.isfinite(a)) or x < 0.0 or math.isnan(x):
        raise ValueError("invalid Gamma arguments")
    if x == 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    factor = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1.0:
        term = total = 1.0 / a
        for j in range(1, 513):
            term *= x / (a + j)
            total += term
            if abs(term) <= abs(total) * 2e-14:
                return min(1.0, max(0.0, 1.0 - factor * total))
    else:
        tiny = 1e-300
        b = x + 1.0 - a
        c, d = 1.0 / tiny, 1.0 / b
        fraction = d
        for j in range(1, 513):
            numerator = -j * (j - a)
            b += 2.0
            d = b + numerator * d
            if abs(d) < tiny:
                d = math.copysign(tiny, d)
            c = b + numerator / c
            if abs(c) < tiny:
                c = math.copysign(tiny, c)
            d = 1.0 / d
            change = d * c
            fraction *= change
            if abs(change - 1.0) <= 2e-14:
                return min(1.0, max(0.0, factor * fraction))
    raise ArithmeticError("Gamma tail failed to converge")


class _Model:
    def __init__(self, positive, count):
        self.count = max(1, count)
        self.scale = max(positive) if positive else 1.0
        self.values = sorted(value / self.scale for value in positive)
        size = len(self.values)
        self.suffix = [0.0] * (size + 1)
        for j in range(size - 1, -1, -1):
            self.suffix[j] = self.suffix[j + 1] + self.values[j]
        self.mean = self.suffix[0] / self.count
        self.positive_mass = size / self.count
        self.shape, self.gamma_scale, self.weight = 1.0, 1.0, 0.0
        self.stationary, self.endgames = {}, {}
        if size >= 4:
            mean = self.suffix[0] / size
            variance = math.fsum((value - mean) ** 2 for value in self.values) / size
            if variance > 0.0 and mean > 0.0:
                raw = min(80.0, max(0.12, mean * mean / variance))
                self.shape = math.exp(size / (size + 6.0) * math.log(raw))
                self.gamma_scale = mean / self.shape
                # 32 is a regularization count, not a reward-scale assumption.
                self.weight = (32.0 / (self.count + 32.0)
                               * min(1.0, (size - 1.0) / 7.0)
                               * min(1.0, variance / (0.02 * mean * mean)))

    def stoploss(self, threshold):
        """E[(R-threshold)+] in normalized reward units."""
        if threshold <= 0.0:
            return self.mean
        index = bisect.bisect_right(self.values, threshold)
        empirical = max(0.0, (self.suffix[index]
                             - (len(self.values) - index) * threshold) / self.count)
        if self.weight == 0.0:
            return empirical
        try:
            x = threshold / self.gamma_scale
            gamma = self.positive_mass * max(
                0.0,
                self.shape * self.gamma_scale * _gamma_q(self.shape + 1.0, x)
                - threshold * _gamma_q(self.shape, x),
            )
            answer = (1.0 - self.weight) * empirical + self.weight * gamma
            if not math.isfinite(answer):
                raise ArithmeticError("nonfinite fitted tail")
            return answer
        except (ArithmeticError, ValueError, OverflowError, ZeroDivisionError):
            self.weight = 0.0
            return empirical

    def threshold(self, lockout, remaining):
        if lockout <= 0 or remaining <= 1 or self.mean <= 0.0:
            return 0.0
        end = min(64, max(32, 2 * lockout + 2))
        if remaining <= end:
            if lockout not in self.endgames:
                values, thresholds = [0.0], [0.0]
                for n in range(1, end + 1):
                    continuation = values[max(0, n - lockout - 1)]
                    boundary = max(0.0, values[n - 1] - continuation)
                    thresholds.append(boundary)
                    values.append(values[n - 1] + self.stoploss(boundary))
                self.endgames[lockout] = thresholds
            return self.endgames[lockout][remaining]
        if lockout not in self.stationary:
            low, high = 0.0, self.mean
            for _ in range(40):
                gain = (low + high) / 2.0
                if self.stoploss(lockout * gain) > gain:
                    low = gain
                else:
                    high = gain
            self.stationary[lockout] = lockout * ((low + high) / 2.0)
        return self.stationary[lockout]


class _Adaptive:
    def __init__(self):
        self.reset()

    def reset(self):
        self.positive = []
        self.count = 0
        self.last_t = 0
        self.total_rounds = None
        self.model = None
        self.fitted_count = 0

    def observe(self, reward):
        if math.isfinite(reward):
            self.count += 1
            if reward > 0.0:
                self.positive.append(reward)

    def decide(self, reward, lockout, t, T, is_locked):
        if t == 1 or t <= self.last_t or T != self.total_rounds:
            self.reset()
        self.last_t, self.total_rounds = t, T
        if is_locked or not math.isfinite(reward) or reward <= 0.0:
            self.observe(reward)
            return False
        if lockout <= 0 or t >= T:
            self.observe(reward)
            return True
        # Fit before observing the current offer, avoiding self-influence.
        if self.model is None or self.count - self.fitted_count >= 8:
            self.model = _Model(self.positive, self.count)
            self.fitted_count = self.count
        remaining = max(1, T - t + 1)
        boundary = self.model.threshold(max(0, lockout), remaining)
        decision = bool(reward / self.model.scale >= boundary)
        self.observe(reward)
        return decision


_state = _Adaptive()


def play(reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
    return _state.decide(float(reward), lockout, t, T, is_locked)
