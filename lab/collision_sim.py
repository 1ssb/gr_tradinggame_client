"""Round 3 collision game: compare a candidate against a collision-naive team.

Rule assumed (from the user): if two or more teams accept the same round,
nobody is paid and every acceptor is still locked out for L rounds.
other_scores for each team lists (score, locked) of the other teams after
round t-1, in a fixed order. `--flags A`: locked means locked during round t-1.
`--flags B`: locked means locked going into round t.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import random
import statistics
import sys

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R2 = load(REPOSITORY / "rounds" / "round2" / "solution.py", "r2")
R3 = load(REPOSITORY / "rounds" / "round3" / "solution.py", "r3")


def bot(kind, seed):
    rng = random.Random(seed)
    def play(reward, lockout, t, T, score, others, locked):
        if kind == "greedy":
            return True
        if kind == "novice":
            return reward > 0
        if kind == "pro":
            return reward > 0.6
        return rng.random() < 0.5
    return play


def make(kind, seed):
    if kind == "naive":
        return R2.AdaptiveStopping().play
    if kind == "aware":
        return R3.CollisionAware().play
    return bot(kind, seed)


def game(kinds, rewards, flags, L=15):
    n, T = len(kinds), len(rewards)
    players = [make(k, 1000 + i) for i, k in enumerate(kinds)]
    score = [0.0] * n
    until = [0] * n
    shown = [False] * n
    collisions = [0] * n
    for t in range(1, T + 1):
        x = float(rewards[t - 1])
        locked = [t <= until[i] for i in range(n)]
        acceptors = []
        for i in range(n):
            others = [] if t == 1 else [(score[j], shown[j]) for j in range(n) if j != i]
            if players[i](x, L, t, T, score[i], others, locked[i]) and not locked[i]:
                acceptors.append(i)
        if len(acceptors) == 1:
            score[acceptors[0]] += x
        else:
            for i in acceptors:
                collisions[i] += 1
        for i in acceptors:
            until[i] = t + L
        # Flags the next round will see.
        shown = locked if flags == "A" else [t + 1 <= until[i] for i in range(n)]
    return score, collisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--flags", default="A")
    parser.add_argument("--field", default="greedy,novice,pro,random,naive,naive,naive,naive,naive,naive")
    args = parser.parse_args()
    field = args.field.split(",")
    gains, aware_s, naive_s, aware_c, naive_c = [], [], [], [], []
    for g in range(args.games):
        rewards = np.random.default_rng(g).normal(0.0, 1.0, 2000)
        s_aware, c_aware = game(field + ["aware"], rewards, args.flags)
        s_naive, c_naive = game(field + ["naive"], rewards, args.flags)
        aware_s.append(s_aware[-1]); naive_s.append(s_naive[-1])
        aware_c.append(c_aware[-1]); naive_c.append(c_naive[-1])
        gains.append(s_aware[-1] - s_naive[-1])
    se = statistics.stdev(gains) / len(gains) ** 0.5
    print(f"flags={args.flags} field={args.field} games={args.games}")
    print(f"  aware  mean {statistics.mean(aware_s):8.2f}  max {max(aware_s):8.2f}  collisions {statistics.mean(aware_c):5.1f}")
    print(f"  naive  mean {statistics.mean(naive_s):8.2f}  max {max(naive_s):8.2f}  collisions {statistics.mean(naive_c):5.1f}")
    print(f"  gain   {statistics.mean(gains):+8.2f} +- {se:.2f}")


if __name__ == "__main__":
    main()
