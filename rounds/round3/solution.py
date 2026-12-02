"""Round 3 strategy: distribution-free adaptive optimal stopping, hardened.

This is the Round 2 rule with cheap safeguards for unknown Round 3 changes.
Every reward is observed, including rounds spent in lockout, and the empirical
law of the most recent `window` rewards is treated as the reward law. With n
rounds remaining (current round included), lockout L, and V_k the value of k
remaining rounds while free,

    V_k = V_{k-1} + E[(X - theta_k)^+],   theta_k = V_{k-1} - V_{k-L-1},

with V_k = 0 for k <= 0. The offer x is accepted iff x > theta_n, so a
non-positive reward is never accepted.

Safeguards against Round 3 surprises:
- A sliding window over recent rewards tracks drift or a regime switch.
- Lockout and T are read on every call. The recursion length is capped at
  `horizon_cap`, where the threshold has long converged, so a longer game
  cannot blow the time budget. A compute-time guard reuses the last threshold
  if a game ever gets expensive.
- If T is missing, invalid, or exceeded by t, the horizon is treated as long.
- Any odd input (non-finite reward, None, wrong types) returns False and never
  raises.

Only the standard library is used. State resets whenever a new game starts.
"""

from bisect import bisect_left, bisect_right, insort
from collections import deque
import math
import time


def _number(value, default):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) else default


class AdaptiveStopping:
    def __init__(self, warmup=10, window=800, horizon_cap=2000, time_budget=30.0):
        # warmup: minimum number of observed rewards before any acceptance.
        # window: number of most recent rewards forming the empirical law
        #   (None keeps the whole game, which is the Round 2 rule). 800 was picked
        #   with lab/sim.py: within 0.2 percent of Round 2 on stationary laws and
        #   2 to 3.5 percent better under drift or a mid-game regime switch.
        # horizon_cap: cap on the recursion length.
        # time_budget: seconds of compute per game before the threshold is
        #   recomputed only every 32nd decision.
        self.warmup = int(warmup)
        self.window = None if window is None else max(int(window), 1)
        self.horizon_cap = max(int(horizon_cap), 2)
        self.time_budget = float(time_budget)
        self.reset()

    def reset(self):
        self.sorted_rewards = []
        self.recent = deque()
        self.suffix = [0.0]
        self.dirty = True
        self.last_t = None
        self.spent = 0.0
        self.decisions = 0
        self.cached = None

    def observe(self, reward):
        if reward is None:
            return
        insort(self.sorted_rewards, reward)
        self.recent.append(reward)
        if self.window is not None and len(self.recent) > self.window:
            old = self.recent.popleft()
            del self.sorted_rewards[bisect_left(self.sorted_rewards, old)]
        self.dirty = True

    def _refresh_suffix(self):
        if not self.dirty:
            return
        rewards = self.sorted_rewards
        suffix = [0.0] * (len(rewards) + 1)
        running = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running += rewards[index]
            suffix[index] = running
        self.suffix = suffix
        self.dirty = False

    def threshold(self, remaining, lockout):
        """Acceptance threshold with `remaining` rounds left, current one included."""
        if remaining <= 1 or lockout <= 0 or not self.sorted_rewards:
            return 0.0
        self._refresh_suffix()
        rewards, suffix = self.sorted_rewards, self.suffix
        count = len(rewards)
        inverse = 1.0 / count
        steps = min(int(remaining), self.horizon_cap)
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
        try:
            return self._play(reward, lockout, t, T, is_locked)
        except Exception:
            return False

    def _play(self, reward, lockout, t, T, is_locked):
        x = _number(reward, None)
        t = _number(t, None)
        if t is None:
            t = (self.last_t or 0) + 1
        if self.last_t is not None and (t < self.last_t or t <= 1):
            self.reset()
        self.last_t = t
        self.observe(x)
        if is_locked or x is None or x <= 0:
            return False
        T = _number(T, None)
        remaining = self.horizon_cap if T is None or t > T else T - t + 1
        if len(self.sorted_rewards) < self.warmup and remaining > 1:
            return False
        lockout = int(max(0.0, min(_number(lockout, 15.0), 1e6)))
        self.decisions += 1
        if self.spent > self.time_budget and self.cached is not None and self.decisions % 32:
            theta = self.cached
        else:
            started = time.perf_counter()
            theta = self.threshold(max(1, remaining), lockout)
            self.spent += time.perf_counter() - started
            self.cached = theta
        return bool(x > theta)


_policy = AdaptiveStopping()


def play(reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
    return _policy.play(reward, lockout, t, T, your_score, other_scores, is_locked)
