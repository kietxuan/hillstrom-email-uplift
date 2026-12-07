"""Hand-calculated teaching examples must agree with the scientific definitions."""
import unittest
import numpy as np
from presentation.explainers import teaching_cases, teaching_qini
from src.metrics import qini_curve


class TeachingArithmeticTests(unittest.TestCase):
    def test_response_and_incremental_effect_prioritize_different_customers(self):
        d = teaching_cases().set_index("customer")
        self.assertGreater(d.loc["A", "p_mens"], d.loc["B", "p_mens"])
        self.assertAlmostEqual(d.loc["A", "uplift_mens"], .02)
        self.assertAlmostEqual(d.loc["B", "uplift_mens"], .20)

    def test_same_customer_action_order_is_unchanged_by_shared_subtraction(self):
        for row in teaching_cases().itertuples():
            p = np.array([row.p_control, row.p_mens, row.p_womens])
            np.testing.assert_array_equal(np.argsort(p), np.argsort(p-row.p_control))

    def test_qini_vertices_match_observed_arm_counts(self):
        records, points = teaching_qini()
        np.testing.assert_array_equal(points.n_treatment, [2, 4, 6])
        np.testing.assert_array_equal(points.n_control, [2, 4, 6])
        np.testing.assert_array_equal(points.visits_treatment, [2, 3, 3])
        np.testing.assert_array_equal(points.visits_control, [0, 1, 2])
        x, gain = qini_curve(records.visit, records.score, records.treatment)
        np.testing.assert_array_equal(x, [0, 4, 8, 12])
        np.testing.assert_allclose(gain, [0, 2, 2, 1])


if __name__ == "__main__":
    unittest.main()
