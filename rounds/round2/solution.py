"""Round 2 strategy: distribution-free adaptive optimal stopping.

The reward law is treated as unknown. Every reward is observed, including
rounds spent in lockout, so the policy builds the empirical distribution of
this game's rewards online and plays the finite-horizon optimal rule for that
empirical law. With n rounds remaining (current round included), lockout L,
and V_k the value of k remaining rounds while free,

    V_k = V_{k-1} + E[(X - theta_k)^+],   theta_k = V_{k-1} - V_{k-L-1},

with V_k = 0 for k <= 0. The offer x is accepted iff x > theta_n. Since V is
nondecreasing, theta_n >= 0, so a non-positive reward is never accepted.
The expectation is the empirical tail mean, evaluated with a sorted sample
and suffix sums, so one decision costs O(n log m) with m observed rewards.

Only the standard library is used. State resets whenever a new game starts.
"""

from bisect import bisect_right, insort
import math

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


def _normal_tail(mu, sigma, theta):
    # E[(X - theta)^+] for X ~ N(mu, sigma^2).
    if sigma <= 0.0:
        return max(mu - theta, 0.0)
    z = (theta - mu) / sigma
    return sigma * math.exp(-0.5 * z * z) * _INV_SQRT_2PI + (mu - theta) * 0.5 * math.erfc(z / _SQRT2)


class AdaptiveStopping:
    def __init__(self, warmup=3, horizon_cap=None, parametric_weight=150.0):
        # warmup: minimum number of observed rewards before any acceptance.
        # horizon_cap: optional cap on the recursion length; the threshold
        # converges to its stationary value far from the end of the game.
        self.warmup = int(warmup)
        self.horizon_cap = horizon_cap
        # parametric_weight k: blend a normal fit (mean and spread of the
        # observed rewards) with the raw empirical law, weight k / (k + m)
        # after m rewards. Two moments settle long before a whole
        # distribution does, and the empirical law takes over later.
        self.parametric_weight = float(parametric_weight)
        self.reset()

    def reset(self):
        self.sorted_rewards = []
        self.total = 0.0
        self.total_sq = 0.0
        self.suffix = [0.0]
        self.suffix_size = 0
        self.last_t = None
        self.last_T = None

    def observe(self, reward):
        if math.isfinite(reward):
            insort(self.sorted_rewards, reward)
            self.total += reward
            self.total_sq += reward * reward

    def _refresh_suffix(self):
        rewards = self.sorted_rewards
        if self.suffix_size == len(rewards):
            return
        suffix = [0.0] * (len(rewards) + 1)
        running = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running += rewards[index]
            suffix[index] = running
        self.suffix = suffix
        self.suffix_size = len(rewards)

    def threshold(self, remaining, lockout):
        """Acceptance threshold with `remaining` rounds left, current one included."""
        if remaining <= 1 or lockout <= 0:
            return 0.0
        self._refresh_suffix()
        rewards, suffix = self.sorted_rewards, self.suffix
        count = len(rewards)
        inverse = 1.0 / count
        steps = remaining if self.horizon_cap is None else min(remaining, int(self.horizon_cap))
        gap = lockout + 1
        values = [0.0] * steps
        previous = 0.0
        weight = self.parametric_weight / (self.parametric_weight + count) if self.parametric_weight > 0 else 0.0
        if weight > 0.0:
            mu = self.total / count
            variance = (self.total_sq - count * mu * mu) / (count - 1) if count > 1 else 0.0
            sigma = math.sqrt(max(variance, 0.0))
        for k in range(1, steps):
            base = values[k - gap] if k > gap else 0.0
            theta = previous - base
            index = bisect_right(rewards, theta)
            gain = (suffix[index] - theta * (count - index)) * inverse
            if weight > 0.0:
                gain = weight * _normal_tail(mu, sigma, theta) + (1.0 - weight) * gain
            previous += gain
            values[k] = previous
        return values[steps - 1] - (values[steps - gap] if steps > gap else 0.0)

    def play(self, reward, lockout, t, T, your_score, other_scores, is_locked):
        if self.last_t is not None and (t <= self.last_t or T != self.last_T):
            self.reset()
        self.last_t, self.last_T = t, T
        self.observe(reward)
        if is_locked or not math.isfinite(reward) or reward <= 0:
            return False
        remaining = T - t + 1
        if len(self.sorted_rewards) < self.warmup and remaining > 1:
            return False
        return bool(reward > self.threshold(max(1, remaining), max(0, int(lockout))))


_policy = AdaptiveStopping()


def play(reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
    return _policy.play(reward, lockout, t, T, your_score, other_scores, is_locked)
