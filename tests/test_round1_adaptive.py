"""Numerical and causal-contract tests for the original adaptive candidate."""

import ast
import math
from pathlib import Path
import random
import unittest

from rounds.round1.analysis.adaptive_gamma_policy import _Adaptive, _Model, _gamma_q


class AdaptiveCandidateTests(unittest.TestCase):
    def test_gamma_tail_against_exact_exponential_and_integer_shapes(self):
        for x in (0.0, 1e-10, 0.01, 0.25, 1.0, 2.0, 8.0, 50.0):
            with self.subTest(x=x):
                self.assertAlmostEqual(_gamma_q(1.0, x), math.exp(-x), delta=3e-14)
                self.assertAlmostEqual(_gamma_q(2.0, x), math.exp(-x) * (1.0 + x), delta=3e-14)
        self.assertEqual(_gamma_q(2.0, math.inf), 0.0)
        for shape in (0.12, 0.5, 1.0, 2.0, 10.0, 80.0):
            previous = 1.0
            for x in (0.0, 0.01, 0.1, 1.0, 5.0, 20.0, 80.0, 200.0):
                q = _gamma_q(shape, x)
                self.assertTrue(math.isfinite(q) and 0.0 <= q <= previous + 1e-14)
                previous = q

    def test_stoploss_exponential_atom_and_empirical(self):
        model = _Model([1.0, 2.0, 3.0, 4.0], 8)
        model.shape, model.gamma_scale, model.weight = 1.0, 0.25, 1.0
        for boundary in (0.01, 0.2, 1.0, 5.0):
            self.assertAlmostEqual(model.stoploss(boundary), 0.125 * math.exp(-boundary / 0.25), delta=1e-14)
        model.weight = 0.0
        for boundary in (0.0, 0.1, 0.4, 0.9, 2.0):
            expected = sum(max(value / 4.0 - boundary, 0.0) for value in (1, 2, 3, 4)) / 8
            self.assertAlmostEqual(model.stoploss(boundary), expected, places=14)

    def test_finite_horizon_matches_independent_discrete_dp(self):
        rewards = [1.0, 1.0, 3.0, 7.0]
        model = _Model(rewards, 6)
        model.weight = 0.0
        normalized = [value / 7.0 for value in rewards] + [0.0, 0.0]
        for lockout in (0, 1, 2, 15):
            values = [0.0]
            for n in range(1, 33):
                later = values[max(0, n - lockout - 1)]
                boundary = values[n - 1] - later
                self.assertAlmostEqual(model.threshold(lockout, n), boundary, places=12)
                values.append(sum(max(values[n - 1], r + later) for r in normalized) / 6)
        constant = _Model([1.0] * 20, 20)
        self.assertEqual([constant.threshold(1, n) for n in range(1, 7)], [0, 1, 0, 1, 0, 1])

    def test_stationary_boundary_solves_fixed_point(self):
        model = _Model([0.25, 0.5, 1.0, 3.0, 10.0] * 8, 50)
        for lockout in (1, 3, 15):
            boundary = model.threshold(lockout, 2000)
            self.assertAlmostEqual(boundary / lockout, model.stoploss(boundary), delta=1e-11)

    def test_endgame_zero_lockout_and_negative_boundaries(self):
        state = _Adaptive()
        self.assertFalse(state.decide(-2.0, 0, 1, 10, False))
        self.assertTrue(state.decide(0.001, 0, 2, 10, False))
        self.assertFalse(state.decide(100.0, 15, 3, 10, True))
        self.assertTrue(state.decide(1e-30, 15, 10, 10, False))
        self.assertFalse(state.decide(math.nan, 15, 1, 10, False))

    def test_locked_observations_used_and_resets_clean(self):
        state = _Adaptive()
        state.decide(1.0, 15, 1, 2000, False)
        for t in range(2, 17):
            self.assertFalse(state.decide(100.0, 15, t, 2000, True))
        state.decide(1.0, 15, 17, 2000, False)
        self.assertEqual(state.count, 17)
        self.assertEqual(state.fitted_count, 16)
        self.assertEqual(state.model.scale, 100.0)
        state.decide(2.0, 15, 2, 2000, True)
        self.assertEqual(state.count, 1)
        state.decide(3.0, 15, 3, 3000, True)
        self.assertEqual(state.count, 1)
        state.decide(4.0, 15, 1, 3000, True)
        self.assertEqual(state.positive, [4.0])

    def test_scale_equivariance_and_non_gamma_histories(self):
        rng = random.Random(20261202)
        rewards = [0.0 if t % 7 == 0 else rng.lognormvariate(0.0, 1.3) for t in range(400)]
        decisions = []
        for scale in (1e-120, 1.0, 1e120):
            state, trace, locked_until = _Adaptive(), [], 0
            for t, reward in enumerate(rewards, 1):
                answer = state.decide(scale * reward, 15, t, len(rewards), t <= locked_until)
                self.assertIs(type(answer), bool)
                trace.append(answer)
                if answer:
                    locked_until = t + 15
            decisions.append(trace)
        self.assertEqual(decisions[0], decisions[1])
        self.assertEqual(decisions[1], decisions[2])
        for history in ([1.0] * 50, [1e-200, 1e200] * 50, [0.1] * 99 + [1000.0]):
            model = _Model(history, len(history) + 10)
            losses = [model.stoploss(x) for x in (0, 0.01, 0.1, 1.0, 10.0)]
            self.assertTrue(all(math.isfinite(x) and x >= 0 for x in losses))
            self.assertTrue(all(a >= b - 1e-14 for a, b in zip(losses, losses[1:])))

    def test_source_uses_only_standard_library_imports(self):
        source = (Path(__file__).resolve().parents[1] / "rounds" / "round1" / "analysis" / "adaptive_gamma_policy.py").read_text()
        imports = {alias.name.split(".")[0] for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Import) for alias in node.names}
        self.assertEqual(imports, {"bisect", "math"})


if __name__ == "__main__":
    unittest.main()
