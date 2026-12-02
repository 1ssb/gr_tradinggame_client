"""Original conditional exponential-renewal Monte Carlo for record-score objectives.

The reward law and record-ranking objective may be public challenge facts;
the full independent payout and exactly-next-L-lockout model used here still
requires agreement with the actual game mechanics. No portal is contacted.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np


HORIZON = 2000
LOCKOUT = 15
MEAN = 10.0
TARGETS = (2942.0, 3000.0)
BEST_COUNTS = (1, 5, 10, 20)


def stationary_mean_threshold() -> float:
    low, high = 0.0, LOCKOUT * MEAN
    for _ in range(100):
        middle = (low + high) / 2
        if middle < LOCKOUT * MEAN * math.exp(-middle / MEAN):
            low = middle
        else:
            high = middle
    return (low + high) / 2


def exact_fixed_mean(threshold: float) -> float:
    probability = math.exp(-threshold / MEAN)
    values = np.zeros(HORIZON + 1)
    for n in range(1, HORIZON + 1):
        values[n] = (1 - probability) * values[n - 1] + probability * (threshold + MEAN + values[max(n - LOCKOUT - 1, 0)])
    return float(values[-1])


def finite_horizon_reference() -> tuple[np.ndarray, np.ndarray]:
    values, thresholds = np.zeros(HORIZON + 1), np.zeros(HORIZON + 1)
    for n in range(1, HORIZON + 1):
        thresholds[n] = values[n - 1] - values[max(n - LOCKOUT - 1, 0)]
        values[n] = values[n - 1] + MEAN * math.exp(-thresholds[n] / MEAN)
    return values, thresholds


def renewal_scores(thresholds: np.ndarray, games: int, seed: int) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    probability = np.exp(-thresholds / MEAN)
    denominator = np.log1p(-probability)[:, None]
    scores = np.zeros((len(thresholds), games))
    elapsed_rounds = np.zeros_like(scores, dtype=np.int64)
    for cycle in range(HORIZON // (LOCKOUT + 1) + 2):
        if not np.any(elapsed_rounds < HORIZON):
            return scores, cycle
        # Common random numbers index accepted cycles, not actual round-level
        # reward sequences. Every threshold retains its correct marginal law.
        uniforms = np.maximum(rng.random(games), np.finfo(float).tiny)
        waits = np.ceil(np.log(uniforms)[None, :] / denominator).astype(np.int64)
        excess = rng.exponential(MEAN, games)
        acceptance_round = elapsed_rounds + waits
        accepts = acceptance_round <= HORIZON
        scores += accepts * (thresholds[:, None] + excess[None, :])
        elapsed_rounds = np.where(accepts, acceptance_round + LOCKOUT, HORIZON + 1)
    raise RuntimeError("Renewal simulation exceeded its deterministic cycle bound")


def estimate(values: np.ndarray) -> dict:
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return {"mean": mean, "standard_error": se, "monte_carlo_95_percent_interval": [mean - 1.96 * se, mean + 1.96 * se], "samples": len(values)}


def probability_estimate(hits: int, games: int) -> dict:
    probability = hits / games
    z = 1.96
    denominator = 1 + z * z / games
    center = (probability + z * z / (2 * games)) / denominator
    half_width = z * math.sqrt(probability * (1 - probability) / games + z * z / (4 * games * games)) / denominator
    return {"hits": hits, "games": games, "probability": probability, "wilson_95_percent_interval": [center - half_width, center + half_width]}


def direct_finite_reference(games: int, seed: int, fixed_threshold: float) -> dict:
    rng = np.random.default_rng(seed)
    values, thresholds = finite_horizon_reference()
    scores = np.zeros((2, games))
    cooldown = np.zeros((2, games), dtype=np.int64)
    for t in range(1, HORIZON + 1):
        rewards = rng.exponential(MEAN, games)
        locked = cooldown > 0
        decision_thresholds = np.array([thresholds[HORIZON - t + 1], fixed_threshold])[:, None]
        accepts = (~locked) & (rewards[None, :] >= decision_thresholds)
        scores += accepts * rewards[None, :]
        cooldown = np.where(locked, cooldown - 1, np.where(accepts, LOCKOUT, 0))
    return {
        "games": games, "pairing": "Same actual round-level rewards across these two policies",
        "finite_horizon_expected_score_reference": {"exact_expected_score": float(values[-1]), "simulation": estimate(scores[0]), "initial_threshold": float(thresholds[-1]), "final_round_threshold": float(thresholds[1])},
        "fixed_stationary_mean_reference": {"threshold": fixed_threshold, "exact_expected_score": exact_fixed_mean(fixed_threshold), "simulation": estimate(scores[1])},
        "paired_finite_minus_fixed": estimate(scores[0] - scores[1]),
        "interpretation": "This finite-horizon reference optimizes expected score, not best-of-K or record-hit probability",
    }


def run(games: int, seed: int) -> dict:
    started = time.perf_counter()
    mean_threshold = stationary_mean_threshold()
    thresholds = np.sort(np.append(np.arange(15.0, 30.01, 0.5), mean_threshold))
    reference_index = int(np.argmin(abs(thresholds - mean_threshold)))
    scores, cycles = renewal_scores(thresholds, games, seed)
    rows = []
    block_maxima = {}
    for k in BEST_COUNTS:
        blocks = games // k
        block_maxima[k] = scores[:, :blocks * k].reshape(len(thresholds), blocks, k).max(axis=2)
    for index, threshold in enumerate(thresholds):
        rows.append({
            "threshold": float(threshold), "exact_fixed_policy_expected_score": exact_fixed_mean(float(threshold)),
            "score": estimate(scores[index]),
            "best_of": {str(k): estimate(block_maxima[k][index]) for k in BEST_COUNTS},
            "record_hit": {str(int(target)): probability_estimate(int(np.count_nonzero(scores[index] >= target)), games) for target in TARGETS},
        })
    best = {}
    for k in BEST_COUNTS:
        index = int(np.argmax(block_maxima[k].mean(axis=1)))
        best[str(k)] = {
            "threshold": float(thresholds[index]), "estimate": rows[index]["best_of"][str(k)],
            "paired_difference_from_stationary_mean_reference": estimate(block_maxima[k][index] - block_maxima[k][reference_index]),
        }
    record = {}
    for target in TARGETS:
        hit_counts = (scores >= target).sum(axis=1)
        index = int(np.argmax(hit_counts))
        p = float(hit_counts[index] / games)
        record[str(int(target))] = {
            "threshold": float(thresholds[index]), "estimate": rows[index]["record_hit"][str(int(target))],
            "chance_at_least_one_hit_in_K_independent_games": {str(k): 1 - (1 - p) ** k for k in BEST_COUNTS},
        }
    return {
        "kind": "conditional_exponential_record_objective_study", "status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "numpy_version": np.__version__, "games_per_threshold": games, "seed": seed,
        "horizon": HORIZON, "lockout_next_rounds": LOCKOUT, "exponential_mean": MEAN,
        "conditional_model": "Known iid exponential rewards; accepting independently pays full reward and blocks exactly next15 rounds. Actual payout/interaction mechanics must agree before using these conclusions.",
        "pairing": "Common uniforms for accepted-cycle geometric waits and common exponential reward excesses; structurally paired, not identical actual round reward sequences",
        "uncertainty": "Exploratory Monte Carlo intervals for this assumed model; grid selection is not covered by the pointwise intervals, and portal ranking outcomes are not validated",
        "renewal_cycles_simulated": cycles,
        "stationary_mean_reference_threshold": mean_threshold,
        "best_thresholds_by_expected_best_of_K": best,
        "best_thresholds_by_record_hit_probability": record,
        "threshold_results": rows,
        "finite_horizon_expected_score_control": direct_finite_reference(min(512, games), seed + 1, mean_threshold),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "exponential_optimization.json")
    args = parser.parse_args()
    if args.games < max(BEST_COUNTS):
        parser.error("--games must be at least20 for the best-of20 comparison")
    report = run(args.games, args.seed)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, prefix=".exponential-study-", suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(output)
    print(json.dumps({"kind": report["kind"], "output": str(output), "elapsed_seconds": report["elapsed_seconds"], "best_of_K": report["best_thresholds_by_expected_best_of_K"], "record_hit": report["best_thresholds_by_record_hit_probability"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
