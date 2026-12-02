"""Round 3 strategy: collision-aware adaptive stopping.

Collision rule: if two or more teams accept the same round, nobody is paid and
every acceptor is still locked out. A reward x is therefore worth x * q, where
q is the chance that no other free team accepts it this round.

Each round the policy
1. reads other teams' (score, is_locked) from round t-1 and infers, per team,
   which rounds it accepted (a rising lock flag, or a score jump equal to that
   round's reward) and whether it is free now;
2. learns per team how likely it is to accept a reward of size x, from the
   rounds in which that team was free (nearest rewards by rank, shrunk toward
   all teams pooled);
3. records the uncontested value of every past round, y_s = x_s if no other
   team accepted round s and 0 otherwise, and runs the usual finite-horizon
   recursion on the empirical law of y to price the lockout,
       V_k = V_{k-1} + E[(Y - theta_k)^+],  theta_k = V_{k-1} - V_{k-L-1};
4. accepts iff x * q > theta_n, where q is the product over free teams of
   (1 - p_j(x));
5. breaks ties with rivals that think alike: teams that collided with any
   of our last five acceptances are "twins". With n twins free now, a passing
   decision is kept with probability 1 / (1 + n) (twins are left out of q),
   so in-step rivals stop landing on the same round.

With no other teams this reduces to the Round 2 rule. Standard library only.
"""

from bisect import bisect_right, insort
import math
import os
import random


def _number(value, default):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) else default


class CollisionAware:
    def __init__(self, warmup=30, neighbours=25, pooled_neighbours=100, prior_weight=2.0, horizon_cap=2000, spite=0.0, keep_floor=0.0):
        self.warmup = int(warmup)
        self.k = int(neighbours)
        self.k_pool = int(pooled_neighbours)
        self.m = float(prior_weight)
        self.horizon_cap = int(horizon_cap)
        # spite: weight on the reward we deny the strongest rival (the other
        # team with the highest score) when it would otherwise take it alone.
        self.spite = float(spite)
        # keep_floor: lowest probability of keeping a passing decision when
        # in-step rivals are free (1.0 never gives way).
        self.keep_floor = float(keep_floor)
        self.rng = random.Random(int.from_bytes(os.urandom(8), "big") ^ id(self))
        self.reset()

    def reset(self):
        self.last_t = None
        self.rewards = {}          # round -> reward
        self.n_teams = None
        self.flags = []            # per team: {round index of flag: locked}
        self.scores = []           # per team: {round: score after that round}
        self.accepts = []          # per team: set of rounds accepted
        self.last_accept = []      # per team: latest known accepted round
        self.keys = []             # per team: sorted rewards from free rounds
        self.labels = []           # per team: 1 if accepted, aligned with keys
        self.pool_keys, self.pool_labels = [], []
        self.prev_scores = None
        self.offset_votes = [0, 0] # lock flag of round u is flag[u - 1 + d], d in {0, 1}
        self.finalized = 0         # rounds whose uncontested value is recorded
        self.y_sorted, self.suffix, self.suffix_size = [], [0.0], -1
        self.my_accepts = []       # rounds of our acceptances, latest last
        self.my_score = 0.0

    # ---------- bookkeeping of other teams ----------
    def _offset(self):
        return 0 if self.offset_votes[0] > self.offset_votes[1] else 1

    def _lock(self, j, u):
        return self.flags[j].get(u - 1 + self._offset())

    def _align(self, other_scores):
        # Re-identify teams by score: under exclusive claim at most one score
        # changes per round, so unchanged scores pin identities even if the
        # server reorders the list. A stable order maps to itself.
        n = len(other_scores)
        scores = []
        for entry in other_scores:
            try:
                scores.append(_number(entry[0], None))
            except (TypeError, IndexError):
                scores.append(None)
        prev = self.prev_scores
        if prev is None or len(prev) != n:
            self.prev_scores = [0.0 if v is None else v for v in scores]
            return list(other_scores)
        out = [None] * n
        left = []
        for i in range(n):
            if scores[i] is not None and abs(scores[i] - prev[i]) < 1e-9:
                out[i] = i
            else:
                left.append(i)
        for i in list(left):
            for j in range(n):
                if out[j] is None and scores[i] is not None and abs(scores[i] - prev[j]) < 1e-9:
                    out[j] = i
                    left.remove(i)
                    break
        for i in left:
            for j in range(n):
                if out[j] is None:
                    out[j] = i
                    break
        aligned = [other_scores[i] for i in out]
        self.prev_scores = [prev[j] if scores[out[j]] is None else scores[out[j]] for j in range(n)]
        return aligned

    def _ingest(self, t, other_scores):
        r = t - 1
        if r < 1 or not isinstance(other_scores, (list, tuple)):
            return
        other_scores = self._align(other_scores)
        if self.n_teams != len(other_scores):
            if self.n_teams is not None:
                return  # team list changed mid-game; keep what we have
            self.n_teams = len(other_scores)
            n = self.n_teams
            self.flags = [{} for _ in range(n)]
            self.scores = [{} for _ in range(n)]
            self.accepts = [set() for _ in range(n)]
            self.last_accept = [-10**9] * n
            self.keys = [[] for _ in range(n)]
            self.labels = [[] for _ in range(n)]
        for j, entry in enumerate(other_scores):
            try:
                score, locked = entry
            except (TypeError, ValueError):
                continue
            score = _number(score, None)
            self.flags[j][r] = bool(locked)
            if score is None:
                continue
            self.scores[j][r] = score
            before = self.scores[j].get(r - 1, 0.0 if r == 1 else None)
            x = self.rewards.get(r)
            if before is not None and x is not None and abs(score - before) > 1e-12:
                # An uncontested acceptance at round r pays exactly x_r.
                self.accepts[j].add(r)
                self.last_accept[j] = max(self.last_accept[j], r)
                # Calibrate which flag index first shows the lock.
                if self.flags[j].get(r) is True and self.flags[j].get(r - 1) is not True:
                    self.offset_votes[0] += 1
        # Votes for offset 1 need the flag of round r, which pairs with a jump at r - 1.
        for j in range(self.n_teams or 0):
            if r - 1 in self.accepts[j] and self.flags[j].get(r) is True and self.flags[j].get(r - 1) is not True:
                self.offset_votes[1] += 1
        # Rising lock flags reveal acceptances, contested ones included.
        d = self._offset()
        for j in range(self.n_teams or 0):
            for u in (r - d, r + 1 - d):
                now, prev = self._lock(j, u), self._lock(j, u - 1)
                if now is True and prev is False:
                    s = u - 1
                    if s >= 1:
                        self.accepts[j].add(s)
                        self.last_accept[j] = max(self.last_accept[j], s)
        # Round s = t - 2 is now final for every team under either offset.
        s = t - 2
        while self.finalized < s:
            self.finalized += 1
            self._finalize(self.finalized)

    def _finalize(self, s):
        x = self.rewards.get(s)
        if x is None:
            return
        contested = False
        for j in range(self.n_teams or 0):
            accepted = s in self.accepts[j]
            contested = contested or accepted
            free = self._lock(j, s)
            if free is False or (free is None and accepted):
                label = 1 if accepted else 0
                i = bisect_right(self.keys[j], x)
                self.keys[j].insert(i, x)
                self.labels[j].insert(i, label)
                i = bisect_right(self.pool_keys, x)
                self.pool_keys.insert(i, x)
                self.pool_labels.insert(i, label)
        insort(self.y_sorted, 0.0 if contested else x)

    # ---------- acceptance model ----------
    @staticmethod
    def _rate(keys, labels, x, k):
        n = len(keys)
        if n == 0:
            return None, 0
        i = bisect_right(keys, x)
        lo, hi = max(0, i - k // 2), min(n, i + k // 2)
        if hi - lo < k:
            lo, hi = max(0, hi - k), min(n, lo + k)
        return sum(labels[lo:hi]), hi - lo

    def _twins(self, t, lockout):
        recent = self.my_accepts[-5:]
        return {j for j in range(self.n_teams or 0)
                if self.last_accept[j] + lockout < t and any(s in self.accepts[j] for s in recent)}

    def _accept_probabilities(self, t, x, lockout, skip=()):
        pooled_hits, pooled_n = self._rate(self.pool_keys, self.pool_labels, x, self.k_pool)
        pooled = (pooled_hits + 0.5) / (pooled_n + 1.0) if pooled_n else 0.5
        out = {}
        for j in range(self.n_teams or 0):
            if self.last_accept[j] + lockout >= t or j in skip:
                continue  # known to be locked now, or a twin handled by the coin
            hits, n = self._rate(self.keys[j], self.labels[j], x, self.k)
            out[j] = min(max((hits + self.m * pooled) / (n + self.m), 0.0), 1.0)
        return out

    def _clear_probability(self, t, x, lockout, skip=()):
        q = 1.0
        for p in self._accept_probabilities(t, x, lockout, skip).values():
            q *= 1.0 - p
        return q

    def _value(self, t, x, lockout, skip):
        # Expected own gain from accepting, plus the weighted gain denied to
        # the strongest rival if it would otherwise have taken x alone.
        probs = self._accept_probabilities(t, x, lockout, skip)
        q = 1.0
        for p in probs.values():
            q *= 1.0 - p
        value = x * q
        if self.spite > 0.0 and probs:
            r = t - 1
            rival = max(range(self.n_teams), key=lambda j: self.scores[j].get(r, float("-inf")))
            behind = self.scores[rival].get(r, float("-inf")) > self.my_score
            if not behind:
                pass
            elif rival in probs and probs[rival] < 1.0:
                value += self.spite * x * probs[rival] * q / (1.0 - probs[rival])
            elif rival in probs:
                rest = 1.0
                for j, p in probs.items():
                    if j != rival:
                        rest *= 1.0 - p
                value += self.spite * x * rest
        return value

    # ---------- lockout price ----------
    def _threshold(self, remaining, lockout):
        values = self.y_sorted
        count = len(values)
        if remaining <= 1 or lockout <= 0 or count == 0:
            return 0.0
        if self.suffix_size != count:
            suffix = [0.0] * (count + 1)
            running = 0.0
            for i in range(count - 1, -1, -1):
                running += values[i]
                suffix[i] = running
            self.suffix, self.suffix_size = suffix, count
        suffix, inverse = self.suffix, 1.0 / count
        steps = min(int(remaining), self.horizon_cap)
        gap = lockout + 1
        table = [0.0] * steps
        previous = 0.0
        for k in range(1, steps):
            theta = previous - (table[k - gap] if k > gap else 0.0)
            i = bisect_right(values, theta)
            previous += (suffix[i] - theta * (count - i)) * inverse
            table[k] = previous
        return table[steps - 1] - (table[steps - gap] if steps > gap else 0.0)

    # ---------- entry point ----------
    def play(self, reward, lockout, t, T, your_score, other_scores, is_locked):
        try:
            return self._play(reward, lockout, t, T, your_score, other_scores, is_locked)
        except Exception:
            return False

    def _play(self, reward, lockout, t, T, your_score, other_scores, is_locked):
        x = _number(reward, None)
        t = int(_number(t, (self.last_t or 0) + 1))
        if self.last_t is not None and (t <= self.last_t or t <= 1):
            self.reset()
        self.last_t = t
        if x is not None:
            self.rewards[t] = x
        lockout = int(max(0.0, min(_number(lockout, 15.0), 1e6)))
        self._ingest(t, other_scores)
        score = _number(your_score, None)
        self.my_score = score if score is not None else 0.0
        if is_locked or x is None or x <= 0:
            return False
        twins = self._twins(t, lockout)
        decision = self._decide(x, lockout, t, T, twins)
        if decision and twins and self.rng.random() >= max(self.keep_floor, 1.0 / (1.0 + len(twins))):
            decision = False
        if decision:
            self.my_accepts.append(t)
        return decision

    def _decide(self, x, lockout, t, T, twins):
        T = _number(T, None)
        remaining = self.horizon_cap if T is None or t > T else int(T) - t + 1
        if remaining <= 1:
            return bool(self._value(t, x, lockout, twins) > 0)
        if len(self.y_sorted) < self.warmup:
            return False
        return bool(self._value(t, x, lockout, twins) > self._threshold(remaining, lockout))


_policy = CollisionAware()


def play(reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
    return _policy.play(reward, lockout, t, T, your_score, other_scores, is_locked)
