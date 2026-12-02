"""Original conditional reference for a finite-support, independent reward model.

Assumptions: the reward law is known and iid; accepting pays the full offered
reward independently of other players and blocks exactly the next L rounds;
the objective is expected cumulative payout. This module does not establish
those assumptions for the actual challenge and does not modify its strategy.
"""

from __future__ import annotations

import argparse
import json
import math
from numbers import Integral, Real
from pathlib import Path
import tempfile
from typing import NamedTuple, Sequence


PROBABILITY_TOLERANCE = 1e-12


class StationaryReference(NamedTuple):
    gain_per_round: float
    threshold: float


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real numbers")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must contain finite real numbers")
    return converted


def _law(rewards: Sequence[float], probabilities: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    rewards = tuple(_finite_real(value, "rewards") for value in rewards)
    probabilities = tuple(_finite_real(value, "probabilities") for value in probabilities)
    if not rewards or len(rewards) != len(probabilities):
        raise ValueError("rewards and probabilities must have equal, nonzero lengths")
    if any(probability < 0 for probability in probabilities):
        raise ValueError("probabilities must be nonnegative")
    total = math.fsum(probabilities)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=PROBABILITY_TOLERANCE):
        raise ValueError("probabilities must sum to one within absolute tolerance 1e-12")
    # Remove tiny normalization drift instead of accumulating it over a horizon.
    return rewards, tuple(probability / total for probability in probabilities)


def finite_horizon(
    rewards: Sequence[float],
    probabilities: Sequence[float],
    horizon: int,
    lockout: int,
) -> tuple[list[float], list[float | None]]:
    """Return V[0:horizon+1] and thresholds [None, theta_1, ..., theta_horizon].

    Values start in an unlocked state before observing the next reward. For n
    rounds remaining, accepting r leaves max(n-L-1, 0) usable future rounds;
    skipping leaves n-1. Accepting at the threshold is an indifferent choice.
    """
    horizon = _nonnegative_integer(horizon, "horizon")
    lockout = _nonnegative_integer(lockout, "lockout")
    rewards, probabilities = _law(rewards, probabilities)
    values = [0.0]
    thresholds: list[float | None] = [None]
    for n in range(1, horizon + 1):
        skip = values[n - 1]
        continuation = values[max(n - lockout - 1, 0)]
        thresholds.append(skip - continuation)
        value = math.fsum(
            probability * max(skip, reward + continuation)
            for reward, probability in zip(rewards, probabilities)
            if probability > 0
        )
        if not math.isfinite(value):
            raise OverflowError("Conditional value exceeds the floating-point range")
        values.append(value)
    return values, thresholds


def optimal_stationary(
    rewards: Sequence[float],
    probabilities: Sequence[float],
    lockout: int,
) -> StationaryReference:
    """Solve g = E[(R-L*g)+] by bisection and return (g, L*g).

    This is the conditional long-run expected payout per elapsed round and its
    acceptance threshold. The rule may accept equality or skip it without
    changing this reference value. L=0 gives g=E[R+] and threshold zero.
    """
    lockout = _nonnegative_integer(lockout, "lockout")
    rewards, probabilities = _law(rewards, probabilities)
    positive_mean = math.fsum(probability * max(reward, 0.0) for reward, probability in zip(rewards, probabilities))
    if not math.isfinite(positive_mean):
        raise OverflowError("Conditional mean exceeds the floating-point range")
    if positive_mean == 0 or lockout == 0:
        return StationaryReference(positive_mean, 0.0)
    low, high = 0.0, positive_mean
    for _ in range(2048):
        middle = low + (high - low) / 2.0
        if middle == low or middle == high:
            break
        shadow = lockout * middle
        right_hand_side = math.fsum(
            probability * max(reward - shadow, 0.0)
            for reward, probability in zip(rewards, probabilities)
            if probability > 0
        )
        if right_hand_side > middle:
            low = middle
        else:
            high = middle
        if high - low <= 1e-13 * high:
            break
    else:
        raise ArithmeticError("Stationary bisection did not converge")
    gain = low + (high - low) / 2.0
    return StationaryReference(gain, lockout * gain)


def demonstration() -> dict:
    horizon, lockout = 12, 2
    cases = {
        "constant_one": ((1.0,), (1.0,)),
        "rare_tail_same_mean": ((0.0, 1.0, 9.0), (2 / 3, 1 / 4, 1 / 12)),
    }
    results = {}
    for name, (rewards, probabilities) in cases.items():
        values, thresholds = finite_horizon(rewards, probabilities, horizon, lockout)
        stationary = optimal_stationary(rewards, probabilities, lockout)
        results[name] = {
            "rewards": rewards, "probabilities": probabilities,
            "mean_reward": math.fsum(reward * probability for reward, probability in zip(rewards, probabilities)),
            "values_by_rounds_remaining": values,
            "thresholds_by_rounds_remaining": thresholds,
            "stationary_gain_per_round": stationary.gain_per_round,
            "stationary_threshold": stationary.threshold,
        }
    return {
        "kind": "conditional_reference",
        "interpretation": "Mathematical reference under stated assumptions; not actual-game performance",
        "assumptions": [
            "Known iid finite-support reward law",
            "Full independent payout when accepting",
            "Accepting blocks exactly the next L rounds",
            "Expected cumulative payout objective",
        ],
        "horizon": horizon, "lockout": lockout, "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON output path; otherwise print the conditional demonstration")
    args = parser.parse_args()
    report = demonstration()
    if args.output is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, prefix=".conditional-reference-", suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(output)
        print(json.dumps({"kind": "conditional_reference", "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
