"""Offline game engine and robustness benchmark for reward-acceptance strategies.

Mechanics follow what the Round 2 portal traces show: one reward stream per
game is shared by every team, an accepted reward is credited in full, and an
acceptance at round t locks rounds t+1..t+L (next decision at t+L+1). These are
observed mechanics, not organiser-confirmed rules.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))


# Reward laws used to stress a distribution-free strategy. Scale and location
# vary deliberately so that nothing tuned to one law can pass by accident.
DISTRIBUTIONS = {
    "normal": lambda rng, n: rng.normal(0.0, 1.0, n),
    "normal_pos": lambda rng, n: rng.normal(0.5, 1.0, n),
    "normal_neg": lambda rng, n: rng.normal(-0.5, 1.0, n),
    "normal_wide": lambda rng, n: rng.normal(0.0, 50.0, n),
    "exp10": lambda rng, n: rng.exponential(10.0, n),
    "student_t3": lambda rng, n: rng.standard_t(3, n),
    "laplace": lambda rng, n: rng.laplace(0.0, 1.0, n),
    "uniform": lambda rng, n: rng.uniform(-1.0, 1.0, n),
    "lognormal": lambda rng, n: rng.lognormal(0.0, 1.0, n) - 1.5,
    "bimodal": lambda rng, n: np.where(rng.random(n) < 0.9, rng.normal(-1.0, 0.3, n), rng.normal(2.0, 0.5, n)),
    "rare_jackpot": lambda rng, n: np.where(rng.random(n) < 0.02, rng.exponential(20.0, n), rng.normal(-0.2, 0.5, n)),
    # Non-stationary laws (Round 3 hedges). Changes are laid out over the n
    # draws, so the oracle's reference sample is the pooled law of the game.
    "drift_up": lambda rng, n: rng.normal(0.0, 1.0, n) + np.linspace(-1.0, 1.0, n),
    "switch_down": lambda rng, n: rng.normal(0.0, 1.0, n) + np.where(np.arange(n) < n // 2, 0.5, -0.5),
    "switch_scale": lambda rng, n: rng.normal(0.0, 1.0, n) * np.where(np.arange(n) < n // 2, 1.0, 3.0),
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def play_game(policy, rewards, lockout=15):
    """Run one game for a callable with the official seven-argument signature."""
    T = len(rewards)
    score, locked_until = 0.0, 0
    for t in range(1, T + 1):
        reward = float(rewards[t - 1])
        is_locked = t <= locked_until
        if policy(reward, lockout, t, T, score, [], is_locked) and not is_locked:
            score += reward
            locked_until = t + lockout
    return score


class Oracle:
    """Same recursion with the true law, approximated by a large reference sample."""

    def __init__(self, solution_module, reference):
        self.inner = solution_module.AdaptiveStopping(warmup=0)
        self.inner.sorted_rewards = sorted(float(x) for x in reference)
        self.cache = {}

    def __call__(self, reward, lockout, t, T, your_score, other_scores, is_locked):
        if is_locked or reward <= 0:
            return False
        key = (T - t + 1, lockout)
        if key not in self.cache:
            self.cache[key] = self.inner.threshold(*key)
        return reward > self.cache[key]


def _worker(job):
    family, seeds, variants, T, lockout, solution_path = job
    solution = load_module(Path(solution_path), "candidate_solution")
    rng_reference = np.random.default_rng(12345)
    oracle = Oracle(solution, DISTRIBUTIONS[family](rng_reference, 100_000))
    rows = []
    for seed in seeds:
        rewards = DISTRIBUTIONS[family](np.random.default_rng(seed), T)
        row = {"oracle": play_game(oracle, rewards, lockout)}
        for label, kwargs in variants.items():
            policy = solution.AdaptiveStopping(**kwargs)
            row[label] = play_game(policy.play, rewards, lockout)
        rows.append(row)
    return family, rows


def summarise(rows):
    labels = rows[0].keys()
    out = {}
    for label in labels:
        values = np.array([row[label] for row in rows])
        out[label] = {
            "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "p95": float(np.quantile(values, 0.95)), "max": float(values.max()),
        }
    oracle = np.array([row["oracle"] for row in rows])
    for label in labels:
        values = np.array([row[label] for row in rows])
        out[label]["mean_gap_to_oracle"] = float((values - oracle).mean())
        out[label]["gap_se"] = float((values - oracle).std(ddof=1) / math.sqrt(len(rows)))
    first = [label for label in labels if label != "oracle"][0]
    base = np.array([row[first] for row in rows])
    for label in labels:
        diff = np.array([row[label] for row in rows]) - base
        out[label]["pct_vs_first"] = float(100 * diff.mean() / abs(base.mean()))
        out[label]["pct_vs_first_se"] = float(100 * diff.std(ddof=1) / math.sqrt(len(rows)) / abs(base.mean()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--families", nargs="*", default=list(DISTRIBUTIONS))
    parser.add_argument("--variants", default='{"adaptive": {}}', help="JSON: label -> AdaptiveStopping kwargs")
    parser.add_argument("--T", type=int, default=2000)
    parser.add_argument("--lockout", type=int, default=15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--solution", type=Path, default=REPOSITORY / "rounds" / "round2" / "solution.py")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "artifacts" / "round2_benchmark.json")
    args = parser.parse_args()
    variants = json.loads(args.variants)
    chunks = 4
    jobs = []
    for family in args.families:
        seeds = list(range(args.games))
        for c in range(chunks):
            jobs.append((family, seeds[c::chunks], variants, args.T, args.lockout, str(args.solution)))
    started = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers or None) as pool:
        for family, rows in pool.map(_worker, jobs):
            results.setdefault(family, []).extend(rows)
    report = {family: summarise(rows) for family, rows in results.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"games": args.games, "T": args.T, "lockout": args.lockout,
                                       "variants": variants, "results": report}, indent=2))
    labels = ["oracle", *variants]
    print(f"{'family':14s} " + " ".join(f"{label:>22s}" for label in labels))
    for family in args.families:
        cells = []
        for label in labels:
            r = report[family][label]
            cells.append(f"{r['mean']:9.2f} ({r['mean_gap_to_oracle']:+6.2f}±{r['gap_se']:.2f})")
        print(f"{family:14s} " + " ".join(f"{c:>22s}" for c in cells))
    print(f"\npercent change in mean score versus {labels[1]} (paired, +- 1 se)")
    print(f"{'family':14s} " + " ".join(f"{label:>16s}" for label in labels[2:]))
    for family in args.families:
        cells = [f"{report[family][l]['pct_vs_first']:+6.2f}±{report[family][l]['pct_vs_first_se']:.2f}" for l in labels[2:]]
        print(f"{family:14s} " + " ".join(f"{c:>16s}" for c in cells))
    print(f"elapsed {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
