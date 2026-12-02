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


class AdaptiveStopping:
    def __init__(self, warmup=10, horizon_cap=None):
        # warmup: minimum number of observed rewards before any acceptance.
        # horizon_cap: optional cap on the recursion length; the threshold
        # converges to its stationary value far from the end of the game.
        self.warmup = int(warmup)
        self.horizon_cap = horizon_cap
        self.reset()

    def reset(self):
        self.sorted_rewards = []
        self.suffix = [0.0]
        self.suffix_size = 0
        self.last_t = None
        self.last_T = None

    def observe(self, reward):
        if math.isfinite(reward):
            insort(self.sorted_rewards, reward)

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
        for k in range(1, steps):
            base = values[k - gap] if k > gap else 0.0
            theta = previous - base
            index = bisect_right(rewards, theta)
            previous += (suffix[index] - theta * (count - index)) * inverse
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
