"""Focused checks for causal-ranking math, ties and inference contracts."""
import unittest
import numpy as np
import pandas as pd

from src.metrics import (difference_interval, holm_adjust, qini_curve, qini_score,
                         top_fraction_effect, top_fraction_weights)


def slow_curve(y, scores, treatment):
    """Independent threshold-by-threshold oracle, no cumulative sums."""
    x, gains = [0], [0.0]
    for cutoff in sorted(set(scores), reverse=True):
        selected = np.asarray(scores) >= cutoff
        ty = np.asarray(y)[selected & (np.asarray(treatment) == 1)]
        cy = np.asarray(y)[selected & (np.asarray(treatment) == 0)]
        gain = ty.sum() - (cy.mean() * len(ty) if len(cy) else 0)
        x.append(int(selected.sum())); gains.append(float(gain))
    return np.array(x), np.array(gains)


class MetricTests(unittest.TestCase):
    def test_hand_calculated_curve(self):
        # Blocks: treated responder, neutral pair, control responder.
        y, t, s = [1, 0, 0, 1], [1, 1, 0, 0], [3, 2, 2, 1]
        x, gain = qini_curve(y, s, t)
        np.testing.assert_array_equal(x, [0, 1, 3, 4])
        np.testing.assert_allclose(gain, [0, 1, 1, 0])
        self.assertAlmostEqual(qini_score(y, s, t), 1.0)

    def test_constant_score_is_exact_random_baseline(self):
        y, t = [1, 0, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]
        self.assertAlmostEqual(qini_score(y, np.zeros(6), t), 0.0)

    def test_threshold_oracle_and_tie_permutation(self):
        rng = np.random.default_rng(7)
        y, t = rng.integers(0, 2, (2, 100))
        scores = rng.integers(0, 3, 100)
        actual = qini_curve(y, scores, t)
        expected = slow_curve(y, scores, t)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1])
        order = rng.permutation(100)
        self.assertAlmostEqual(qini_score(y, scores, t), qini_score(y[order], scores[order], t[order]))

    def test_fractional_ties_respect_budget(self):
        w = top_fraction_weights([1, 1, 0, 0], 0.25)
        np.testing.assert_allclose(w, [0.5, 0.5, 0, 0])
        self.assertAlmostEqual(w.sum(), 1)
        np.testing.assert_allclose(top_fraction_weights([1, 1, 0, 0], 0.75), [1, 1, 0.5, 0.5])

    def test_top_all_equals_observed_difference(self):
        effect, nt, nc = top_fraction_effect([1, 1, 0, 1, 0], [0, 1, 1, 2, 3], [1, 1, 0, 0, 0], 1)
        self.assertAlmostEqual(effect, 1 - 1 / 3)
        self.assertEqual((nt, nc), (2, 3))

    def test_zero_event_interval_is_not_zero_width(self):
        effect, lo, hi = difference_interval(np.zeros(20), np.zeros(20))
        self.assertEqual(effect, 0)
        self.assertLess(lo, 0); self.assertGreater(hi, 0)
        reverse = difference_interval(np.ones(20), np.zeros(20))
        self.assertLess(reverse[1], 1); self.assertLessEqual(reverse[2], 1)

    def test_holm_known_example(self):
        np.testing.assert_allclose(holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            qini_score([0, 1], [0.1, np.nan], [0, 1])
        with self.assertRaises(ValueError):
            qini_score([0, 1], [0.1, 0.2], [1, 1])


if __name__ == "__main__":
    unittest.main()
