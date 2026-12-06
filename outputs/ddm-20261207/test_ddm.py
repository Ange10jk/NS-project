"""Numerical self-checks for the DDM kernel. Run: python -B -m unittest test_ddm -v"""

import unittest

import numpy as np
from scipy.special import expit

import ddm


def boundaries(grid, boundary, drift):
    s = ddm.s_half(grid, boundary)
    log_s = np.log(np.maximum(s, 1e-300))
    base = np.log(np.pi) - 2 * np.log(boundary) + log_s - 0.5 * drift ** 2 * grid
    return np.exp(base + drift * boundary / 2), np.exp(base - drift * boundary / 2)


class TestDensity(unittest.TestCase):
    def test_choice_probability_ratio_is_exact(self):
        # f_up / f_low = exp(v*b) pointwise, so the ratio of integrals equals logistic(v*b)
        # on any integration range (avoids finite-range normalization artifacts).
        grid = np.linspace(1e-3, 300, 300000)
        for boundary in [0.6, 1.0, 2.0]:
            for drift in [-2.0, -0.5, 0.0, 0.5, 2.0]:
                upper, lower = boundaries(grid, boundary, drift)
                ratio = np.trapezoid(upper, grid) / np.trapezoid(upper + lower, grid)
                self.assertAlmostEqual(ratio, expit(drift * boundary), places=4)

    def test_density_normalized(self):
        grid = np.linspace(1e-4, 200, 150000)
        for boundary in [0.6, 1.0, 1.5]:
            upper, lower = boundaries(grid, boundary, 0.0)
            self.assertAlmostEqual(np.trapezoid(upper + lower, grid), 1.0, delta=0.01)

    def test_joint_density_sums_to_choice_probability(self):
        # For a real trial, integrating the chosen-boundary density over the full RT range
        # recovers the logistic choice probability used by the choice model.
        import pandas as pd
        frame = pd.DataFrame(dict(amount_b=[15.0], delay_b=[30.0], prob_b=[1.0], loss_b=[0.0],
                                  y=[1], rt=[3.0], amount_a=[5.0], delay_a=[0.0], prob_a=[1.0]))
        grid = np.linspace(1e-3, 300, 300000)
        for a_bound in [1.0, 1.5]:
            for log_pref in [-4.0, -2.0]:
                delta = ddm.a.value_difference(frame, "time", log_pref)[0][0]
                beta = 2.0
                upper, lower = boundaries(grid, a_bound, beta * delta / a_bound)
                self.assertAlmostEqual(np.trapezoid(upper + lower, grid), 1.0, delta=0.01)
                self.assertAlmostEqual(np.trapezoid(upper, grid), expit(beta * delta), delta=0.01)


class TestSimulation(unittest.TestCase):
    def test_simulated_choice_rate_matches_logistic(self):
        import pandas as pd
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(dict(amount_b=[8.0, 12.0, 30.0], delay_b=[10.0, 60.0, 120.0],
                                  prob_b=[1.0, 1.0, 1.0], loss_b=[0.0, 0.0, 0.0],
                                  y=[0, 0, 0], rt=[3.0, 3.0, 3.0],
                                  amount_a=[5.0] * 3, delay_a=[0.0] * 3, prob_a=[1.0] * 3))
        params = dict(log_preference=-3.5, beta=3.0, boundary=1.5, t0=0.5)
        draws = np.array([ddm.simulate(frame, "time", params, 2.0, rng)[0] for _ in range(4000)])
        delta = ddm.a.value_difference(frame, "time", params["log_preference"])[0]
        expected = expit(params["beta"] * delta)
        observed = draws.reshape(-1, 3).mean(axis=0)
        np.testing.assert_allclose(observed, expected, atol=0.03)

    def test_rt_within_window(self):
        import pandas as pd
        rng = np.random.default_rng(1)
        frame = pd.DataFrame(dict(amount_b=[8.0, 12.0, 30.0], delay_b=[10.0, 60.0, 120.0],
                                  prob_b=[1.0, 1.0, 1.0], loss_b=[0.0, 0.0, 0.0],
                                  y=[0, 0, 0], rt=[3.0, 3.0, 3.0],
                                  amount_a=[5.0] * 3, delay_a=[0.0] * 3, prob_a=[1.0] * 3))
        _, rt = ddm.simulate(frame, "time", dict(log_preference=-3.5, beta=3.0,
                                                 boundary=1.5, t0=0.5), 2.0, rng)
        self.assertTrue(np.all((rt >= 0.3 - 1e-9) & (rt <= 10.0 + 1e-9)))


if __name__ == "__main__":
    unittest.main()
