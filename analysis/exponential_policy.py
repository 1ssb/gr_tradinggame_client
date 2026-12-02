"""Original exact expected-score policy for known iid exponential rewards.

Conditional mechanics: acceptance receives the full offered reward and blocks
exactly the next L rounds. The portal identifies Round 1 as exponential with
mean 10. This is a comparison candidate; it does not change solution.py.
"""

import math


def finite_exponential(horizon, lockout, mean=10.0):
    """Return values and pre-observation acceptance thresholds for n remaining."""
    if horizon < 0 or lockout < 0 or not math.isfinite(mean) or mean <= 0:
        raise ValueError("require nonnegative horizon/lockout and positive finite mean")
    values, thresholds = [0.0], [0.0]
    for n in range(1, horizon + 1):
        threshold = max(0.0, values[n - 1] - values[max(n - lockout - 1, 0)])
        thresholds.append(threshold)
        values.append(values[n - 1] + mean * math.exp(-threshold / mean))
    return values, thresholds


class ExponentialPolicy:
    """Fixed known law by default; optional inverse-Gamma mean adaptation.

    Setting prior_count to a positive value gives the exponential mean an
    inverse-Gamma prior with shape prior_count+1 and scale prior_count*mean.
    Its posterior mean is plugged into the DP, refitted at most every 8 offers.
    This optional plug-in is not the Bayes-adaptive optimal policy.
    """

    def __init__(self, mean=10.0, prior_count=None):
        if not math.isfinite(mean) or mean <= 0:
            raise ValueError("mean must be positive and finite")
        if prior_count is not None and (not math.isfinite(prior_count) or prior_count <= 0):
            raise ValueError("prior_count must be positive or None")
        self.mean, self.prior_count = mean, prior_count
        self.cache = {}
        self.reset()

    def reset(self):
        self.last_t, self.last_T = 0, None
        self.count, self.total, self.fitted_count = 0, 0.0, -8
        self.fitted_mean = self.mean

    def play(self, reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
        if t == 1 or t <= self.last_t or T != self.last_T:
            self.reset()
        self.last_t, self.last_T = t, T
        answer = False
        if not is_locked and math.isfinite(reward) and reward > 0:
            if lockout <= 0 or t >= T:
                answer = True
            else:
                if self.prior_count is not None and self.count - self.fitted_count >= 8:
                    self.fitted_mean = (self.prior_count * self.mean + self.total) / (self.prior_count + self.count)
                    self.fitted_count = self.count
                    # Only the current posterior plug-in table is useful.
                    self.cache.clear()
                key = (T, lockout, self.fitted_mean)
                if key not in self.cache:
                    self.cache[key] = finite_exponential(T, lockout, self.fitted_mean)[1]
                answer = bool(reward >= self.cache[key][max(1, T - t + 1)])
        if math.isfinite(reward) and reward >= 0:
            self.count += 1
            self.total += reward
        return bool(answer)


_policy = ExponentialPolicy()


def play(reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
    return _policy.play(reward, lockout, t, T, your_score, other_scores, is_locked)
