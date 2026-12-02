"""Original paired synthetic benchmark for the supplied reward/lockout API.

Scoring here is conditional: a successful acceptance independently pays the
full offered reward and blocks exactly the next L rounds. These assumptions
have not been established as the actual challenge rules. Synthetic results
are not portal results or evidence of a winning strategy.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import runpy
import statistics
import sys
import tempfile
import time

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[3]
ROUNDS = 2000
LOCKOUT = 15
FAMILY_NAMES = ("exponential_mean10", "gamma_shape_half", "gamma_shape_two", "uniform_0_20", "rare_tail", "exponential_changepoint")
BASELINE = "starter_always_accept"
CANDIDATE = "adaptive_candidate"


def draw_rewards(family: str, seed: int) -> tuple[np.ndarray, dict]:
    """Use a distinct reproducible RNG stream for every family/seed pair."""
    family_index = FAMILY_NAMES.index(family)
    rng = np.random.default_rng(np.random.SeedSequence([20261202, seed, family_index]))
    if family == "exponential_mean10":
        rewards = rng.exponential(10.0, ROUNDS)
        law = {"distribution": "exponential", "scale": 10.0, "iid": True, "population_mean": 10.0}
    elif family == "gamma_shape_half":
        rewards = rng.gamma(0.5, 20.0, ROUNDS)
        law = {"distribution": "gamma", "shape": 0.5, "scale": 20.0, "iid": True, "population_mean": 10.0}
    elif family == "gamma_shape_two":
        rewards = rng.gamma(2.0, 5.0, ROUNDS)
        law = {"distribution": "gamma", "shape": 2.0, "scale": 5.0, "iid": True, "population_mean": 10.0}
    elif family == "uniform_0_20":
        rewards = rng.uniform(0.0, 20.0, ROUNDS)
        law = {"distribution": "uniform", "low": 0.0, "high": 20.0, "iid": True, "population_mean": 10.0}
    elif family == "rare_tail":
        rewards = rng.choice(np.array([0.0, 5.0, 905.0]), ROUNDS, p=[0.8, 0.19, 0.01])
        law = {"distribution": "finite_support", "rewards": [0.0, 5.0, 905.0], "probabilities": [0.8, 0.19, 0.01], "iid": True, "population_mean": 10.0}
    elif family == "exponential_changepoint":
        rewards = np.concatenate([rng.exponential(3.0, 1000), rng.exponential(30.0, 1000)])
        law = {"distribution": "exponential_changepoint", "first_scale": 3.0, "second_scale": 30.0, "change_after_round": 1000, "iid": False, "population_mean_averaged_over_horizon": 16.5}
    else:
        raise ValueError(f"Unknown family: {family}")
    return rewards, law


def starter_always_accept(reward, lockout, t, T, your_score, other_scores, is_locked):
    return True


def readme_example(reward, lockout, t, T, your_score, other_scores, is_locked):
    return reward > 14.0


def simulate(play, rewards: np.ndarray) -> dict:
    score = 0.0
    cooldown = 0
    accepted = 0
    locked_calls = 0
    callback_seconds = 0.0
    maximum_callback_seconds = 0.0
    started = time.perf_counter()
    for t, value in enumerate(rewards, start=1):
        reward = float(value)
        is_locked = cooldown > 0
        locked_calls += int(is_locked)
        # Placeholder observations are intentionally not a model of opponents.
        others = [] if t == 1 else [(0.0, False) for _ in range(23)]
        tick = time.perf_counter()
        action = play(reward, LOCKOUT, t, ROUNDS, score, others, is_locked)
        callback_elapsed = time.perf_counter() - tick
        callback_seconds += callback_elapsed
        maximum_callback_seconds = max(maximum_callback_seconds, callback_elapsed)
        if not isinstance(action, (bool, np.bool_)):
            raise TypeError("A policy returned a value other than bool/numpy.bool_")
        if is_locked:
            cooldown -= 1
        elif action:
            score += reward
            accepted += 1
            cooldown = LOCKOUT
    if not math.isfinite(score):
        raise ValueError("Nonfinite synthetic total payout")
    return {
        "total_payout": score, "effective_acceptances": accepted,
        "locked_calls": locked_calls, "callback_mean_ms": callback_seconds * 1000 / len(rewards),
        "callback_max_ms": maximum_callback_seconds * 1000,
        "wall_seconds": time.perf_counter() - started,
    }


def _t_critical(degrees_of_freedom: int) -> tuple[float, int]:
    # Approximate two-sided 95% Student-t critical values. Between table entries
    # use the lower df, which increases interval width. This remains an
    # exploratory interval, not a distribution-free guarantee.
    table = ((1, 12.70621), (2, 4.30266), (3, 3.18245), (4, 2.77645), (5, 2.57059),
             (6, 2.44692), (7, 2.36463), (8, 2.30601), (9, 2.26216), (10, 2.22814),
             (12, 2.17882), (15, 2.13145), (20, 2.08597), (30, 2.04228),
             (60, 2.00030), (120, 1.97994))
    return next((critical, df) for df, critical in reversed(table) if df <= degrees_of_freedom)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "standard_error": None, "exploratory_95_percent_interval": None}
    mean = statistics.fmean(values)
    result = {"n": len(values), "mean": mean, "minimum": min(values), "maximum": max(values)}
    if len(values) == 1:
        result.update(standard_error=None, exploratory_95_percent_interval=None)
    else:
        standard_error = statistics.stdev(values) / math.sqrt(len(values))
        critical, table_df = _t_critical(len(values) - 1)
        result.update(
            standard_error=standard_error,
            exploratory_95_percent_interval=[mean - critical * standard_error, mean + critical * standard_error],
            interval_method="Approximate Student-t interval; small synthetic sample, not a guarantee",
            critical_value=critical, critical_value_table_df=table_df,
        )
    return result


def benchmark(solution: Path, seeds: int, families: list[str], include_readme_example: bool) -> dict:
    source = solution.read_bytes()
    report = {
        "kind": "conditional_synthetic_benchmark", "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "solution_path": str(solution.resolve()), "solution_sha256": hashlib.sha256(source).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__,
        "rounds_per_game": ROUNDS, "lockout_next_rounds": LOCKOUT,
        "seed_indices": list(range(seeds)), "families": families,
        "interpretation": "Original synthetic execution and payout comparison; not actual-game, ranking, or portal performance",
        "conditional_scoring_assumptions": [
            "Accepting independently pays the full reward offered that round",
            "Accepting blocks exactly the next 15 rounds; every round is still observed",
            "The reported objective is total payout; competition payout/ranking rules remain unverified",
        ],
        "opponent_inputs": "Empty on round one; afterwards 23 zero-score, unlocked placeholders. No opponent behavior or interaction is simulated.",
        "sampling": "Five iid synthetic families plus an explicitly non-iid changepoint stress case",
        "pairing": "Identical reward sequence for every policy within each family/seed; fresh strategy namespace each game",
        "policy_labels": {BASELINE: "Unchanged starter action: always return True", CANDIDATE: "Current solution.py source snapshot"},
        "games": [],
    }
    if include_readme_example:
        report["policy_labels"]["readme_reward_gt14"] = "Illustrative README threshold only; not an optimized reference"
    started = time.perf_counter()
    captured = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="gr-synthetic-candidate-") as directory:
        snapshot = Path(directory) / "solution_snapshot.py"
        snapshot.write_bytes(source)
        for family in families:
            for seed in range(seeds):
                rewards, law = draw_rewards(family, seed)
                game = {
                    "family": family, "seed_index": seed, "reward_law": law,
                    "reward_sha256": hashlib.sha256(rewards.tobytes()).hexdigest(),
                    "sample_reward_mean": float(rewards.mean()), "policy_results": {},
                }
                with redirect_stdout(captured), redirect_stderr(captured):
                    namespace = runpy.run_path(str(snapshot))
                    candidate = namespace.get("play")
                    if not callable(candidate):
                        raise TypeError("The candidate source must define callable play")
                    policies = [(BASELINE, starter_always_accept), (CANDIDATE, candidate)]
                    if include_readme_example:
                        policies.append(("readme_reward_gt14", readme_example))
                    for name, policy in policies:
                        game["policy_results"][name] = simulate(policy, rewards)
                baseline_score = game["policy_results"][BASELINE]["total_payout"]
                game["paired_deltas_from_starter"] = {
                    name: result["total_payout"] - baseline_score
                    for name, result in game["policy_results"].items() if name != BASELINE
                }
                report["games"].append(game)
    report["by_family"] = {}
    policy_names = list(report["policy_labels"])
    for family in families:
        games = [game for game in report["games"] if game["family"] == family]
        report["by_family"][family] = {
            "policy_total_payout": {
                name: summarize([game["policy_results"][name]["total_payout"] for game in games])
                for name in policy_names
            },
            "paired_deltas_from_starter": {
                name: summarize([game["paired_deltas_from_starter"][name] for game in games])
                for name in policy_names if name != BASELINE
            },
        }
    report["balanced_family_summary"] = {
        "weighting": "Each sample is the equally weighted family-average payout/delta for one seed index; n is number of seeds, not number of games",
        "policy_total_payout": {
            name: summarize([
                statistics.fmean(game["policy_results"][name]["total_payout"] for game in report["games"] if game["seed_index"] == seed)
                for seed in range(seeds)
            ]) for name in policy_names
        },
        "paired_deltas_from_starter": {
            name: summarize([
                statistics.fmean(game["paired_deltas_from_starter"][name] for game in report["games"] if game["seed_index"] == seed)
                for seed in range(seeds)
            ]) for name in policy_names if name != BASELINE
        },
    }
    report["candidate_callback_timing"] = {
        "mean_ms_across_games": statistics.fmean(game["policy_results"][CANDIDATE]["callback_mean_ms"] for game in report["games"]),
        "max_single_call_ms": max(game["policy_results"][CANDIDATE]["callback_max_ms"] for game in report["games"]),
        "scope": "Direct local callbacks; excludes source-loading and server serialization/CPU differences",
    }
    report["suppressed_policy_output_lines"] = len(captured.getvalue().splitlines())
    report["elapsed_seconds"] = time.perf_counter() - started
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8, help="Number of seed indices, starting at zero")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "artifacts" / "challenge1_benchmark.json")
    parser.add_argument("--solution", type=Path, default=REPOSITORY / "rounds" / "round1" / "solution.py")
    parser.add_argument("--families", nargs="+", choices=FAMILY_NAMES, default=list(FAMILY_NAMES))
    parser.add_argument("--include-readme-example", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    sys.dont_write_bytecode = True
    report = benchmark(args.solution.expanduser().resolve(), args.seeds, list(dict.fromkeys(args.families)), args.include_readme_example)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, prefix=".synthetic-benchmark-", suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(output)
    print(json.dumps({
        "kind": report["kind"], "status": report["status"], "games_per_policy": len(report["games"]),
        "seeds": args.seeds, "output": str(output), "elapsed_seconds": round(report["elapsed_seconds"], 3),
        "candidate_paired_mean_delta": report["balanced_family_summary"]["paired_deltas_from_starter"][CANDIDATE]["mean"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
