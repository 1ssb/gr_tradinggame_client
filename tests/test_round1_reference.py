"""Independent small causal-policy checks for the conditional reference."""

import itertools
import math
import unittest

from rounds.round1.analysis.challenge1_reference import finite_horizon, optimal_stationary


def exhaustive_causal_value(rewards, probabilities, horizon, lockout):
    """Enumerate complete causal decision tables, then all complete sequences.

    One policy chooses an action for every observed reward prefix. Each fixed
    policy is evaluated over every full reward sequence before maximizing.
    Maximizing separately for each full sequence would incorrectly give the
    policy advance knowledge of future rewards.
    """
    symbols = range(len(rewards))
    prefixes = [prefix for length in range(1, horizon + 1) for prefix in itertools.product(symbols, repeat=length)]
    prefix_index = {prefix: index for index, prefix in enumerate(prefixes)}
    sequences = []
    for sequence in itertools.product(symbols, repeat=horizon):
        probability = math.prod(probabilities[symbol] for symbol in sequence)
        decisions = [prefix_index[sequence[:length]] for length in range(1, horizon + 1)]
        sequences.append((sequence, probability, decisions))
    best = 0.0
    for policy in range(1 << len(prefixes)):
        expectation = 0.0
        for sequence, probability, decisions in sequences:
            cooldown = 0
            score = 0.0
            for symbol, decision in zip(sequence, decisions):
                if cooldown:
                    cooldown -= 1
                elif policy & (1 << decision):
                    score += rewards[symbol]
                    cooldown = lockout
            expectation += probability * score
        best = max(best, expectation)
    return best


class ConditionalReferenceTests(unittest.TestCase):
    def test_dp_matches_exhaustive_causal_policies(self):
        for rewards, probabilities, horizon, lockout in [
            ((0.0, 2.0), (0.5, 0.5), 3, 1),
            ((0.0, 2.0), (0.5, 0.5), 3, 2),
            ((-1.0, 3.0), (0.75, 0.25), 2, 0),
        ]:
            with self.subTest(rewards=rewards, horizon=horizon, lockout=lockout):
                values, _ = finite_horizon(rewards, probabilities, horizon, lockout)
                expected = exhaustive_causal_value(rewards, probabilities, horizon, lockout)
                self.assertAlmostEqual(values[horizon], expected, places=12)

    def test_acceptance_blocks_exactly_next_l_rounds(self):
        values, thresholds = finite_horizon([1.0], [1.0], 7, 2)
        self.assertEqual(values, [0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0])
        self.assertEqual(thresholds, [None, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
        self.assertEqual(finite_horizon([2], [1], 0, 2), ([0.0], [None]))

    def test_zero_lockout_and_final_round_negative_reward(self):
        values, thresholds = finite_horizon([-2, 3], [0.4, 0.6], 4, 0)
        for n, value in enumerate(values):
            self.assertAlmostEqual(value, n * 1.8)
        self.assertEqual(thresholds, [None, 0.0, 0.0, 0.0, 0.0])
        stationary = optimal_stationary([-2, 3], [0.4, 0.6], 0)
        self.assertAlmostEqual(stationary.gain_per_round, 1.8)
        self.assertEqual(stationary.threshold, 0.0)
        self.assertEqual(finite_horizon([-5, -1], [0.5, 0.5], 1, 15), ([0.0, 0.0], [None, 0.0]))
        self.assertEqual(optimal_stationary([-5, 0], [0.5, 0.5], 15), (0.0, 0.0))

    def test_same_mean_does_not_determine_the_reference(self):
        constant_rewards, constant_probabilities = (1.0,), (1.0,)
        tail_rewards, tail_probabilities = (0.0, 1.0, 9.0), (2 / 3, 1 / 4, 1 / 12)
        self.assertAlmostEqual(sum(r * p for r, p in zip(tail_rewards, tail_probabilities)), 1.0)
        constant = optimal_stationary(constant_rewards, constant_probabilities, 2)
        tail = optimal_stationary(tail_rewards, tail_probabilities, 2)
        self.assertAlmostEqual(constant.gain_per_round, 1 / 3, places=12)
        self.assertAlmostEqual(constant.threshold, 2 / 3, places=12)
        self.assertAlmostEqual(tail.gain_per_round, 9 / 14, places=12)
        self.assertAlmostEqual(tail.threshold, 9 / 7, places=12)
        self.assertAlmostEqual(finite_horizon(tail_rewards, tail_probabilities, 2, 2)[0][2], 5 / 3)
        self.assertEqual(finite_horizon(constant_rewards, constant_probabilities, 2, 2)[0][2], 1.0)

    def test_stationary_fixed_point_and_small_scales(self):
        rewards, probabilities, lockout = (-3.0, 0.0, 2.0, 7.0), (0.1, 0.2, 0.5, 0.2), 3
        gain, threshold = optimal_stationary(rewards, probabilities, lockout)
        self.assertAlmostEqual(gain, sum(p * max(r - threshold, 0) for r, p in zip(rewards, probabilities)), places=12)
        self.assertAlmostEqual(threshold, lockout * gain, places=12)
        tiny = optimal_stationary([1e-100], [1], 2)
        self.assertAlmostEqual(tiny.gain_per_round / 1e-100, 1 / 3, places=12)

    def test_validates_probabilities_numbers_and_integer_parameters(self):
        invalid_laws = [
            ([], []), ([1], [0.5, 0.5]), ([1], [0]), ([1], [0.9]),
            ([1, 2], [-0.1, 1.1]), ([float("nan")], [1]),
            ([float("inf")], [1]), ([1], [float("nan")]),
            ([1], [float("inf")]), ([True], [1]), ([1], [True]),
        ]
        for rewards, probabilities in invalid_laws:
            with self.subTest(rewards=rewards, probabilities=probabilities):
                with self.assertRaises(ValueError):
                    finite_horizon(rewards, probabilities, 2, 1)
                with self.assertRaises(ValueError):
                    optimal_stationary(rewards, probabilities, 1)
        for value in (-1, 1.5, True):
            with self.subTest(integer=value):
                with self.assertRaises(ValueError):
                    finite_horizon([1], [1], value, 1)
                with self.assertRaises(ValueError):
                    finite_horizon([1], [1], 1, value)
                with self.assertRaises(ValueError):
                    optimal_stationary([1], [1], value)
        values, _ = finite_horizon([1, 2], [0.5, 0.5 + 5e-13], 1, 1)
        self.assertAlmostEqual(values[1], 1.5, places=11)


if __name__ == "__main__":
    unittest.main()
