"""Numerical and data-boundary checks. python -m unittest discover -s project -v"""

import unittest

import numpy as np
import pandas as pd

import analysis as a


def design(task, repetitions=1):
    amounts, levels = np.meshgrid([8., 15., 22., 29., 36., 43., 50.],
                                  [.05, .13, .25, .38, .5, .62, .75, .87, .95])
    return pd.DataFrame({"amount_b": np.tile(amounts.ravel(), repetitions),
                         "delay_b": np.tile(levels.ravel() * 200 if task == "time"
                                            else np.zeros(63), repetitions),
                         "prob_b": np.tile(levels.ravel() if task == "risk"
                                           else np.ones(63), repetitions),
                         "loss_b": 0., "y": np.tile(np.arange(63) % 2, repetitions)})


class ModelChecks(unittest.TestCase):
    def test_value_units_and_neutrality(self):
        frame = pd.DataFrame({"amount_b": [10.], "delay_b": [30.], "prob_b": [.5]})
        self.assertAlmostEqual(a.value_difference(frame, "time", np.log(1 / 30))[0][0], 0.)
        self.assertAlmostEqual(a.value_difference(frame, "risk", np.log(1.))[0][0], 0.)
        self.assertLess(a.value_difference(frame, "risk", np.log(.5))[0][0], 0.)
        self.assertGreater(a.value_difference(frame, "risk", np.log(2.))[0][0], 0.)

    def test_gradient_and_finite_extremes(self):
        for task in ["time", "risk"]:
            frame = design(task)
            for discount in ["hyperbolic", "exponential"]:
                theta = np.array([-3., .4] if task == "time" else [-.3, .4])
                directions = np.eye(2) * 1e-5
                numerical = np.array([(a.objective(theta + step, frame, task, discount)[0] -
                                       a.objective(theta - step, frame, task, discount)[0]) / 2e-5
                                      for step in directions])
                np.testing.assert_allclose(a.objective(theta, frame, task, discount)[1],
                                           numerical, rtol=1e-5, atol=1e-6)
                for corner in np.asarray(a.BOUNDS[task]).T:
                    loss, grad = a.objective(corner, frame, task, discount)
                    self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())

    def test_repeated_conditions_never_leak(self):
        frame = design("time", repetitions=3)
        train, test = a.grouped_split(frame, 7)
        keys = ["amount_b", "delay_b", "prob_b", "loss_b"]
        self.assertFalse(set(map(tuple, train[keys].to_numpy())) & set(map(tuple, test[keys].to_numpy())))
        self.assertEqual(len(train) + len(test), len(frame))
        self.assertEqual(set(train.amount_b), set(test.amount_b))
        pd.testing.assert_frame_equal(test, a.grouped_split(frame, 7)[1])

    def test_large_simulation_recovers_known_parameters(self):
        # This checks implementation, not recoverability at the real ~61 trials/person.
        for task, preference in [("time", .05), ("risk", .7)]:
            frame = design(task, repetitions=100)
            truth = {"log_preference": np.log(preference), "beta": 2.}
            frame["y"] = np.random.default_rng(120).binomial(1, a.predict(frame, task, truth))
            result = a.fit_model(frame, task)
            self.assertTrue(result["success"])
            self.assertLess(abs(result["log_preference"] - np.log(preference)), .12)
            self.assertLess(abs(np.log(result["beta"] / 2.)), .15)

    def test_constant_choices_are_flagged(self):
        frame = design("risk")
        frame["y"] = 1
        self.assertTrue(a.fit_model(frame, "risk")["constant_choice"])
        self.assertTrue(np.isnan(a.rho([1, 1, 1], [1, 2, 3])))


class DataChecks(unittest.TestCase):
    def test_raw_screen_and_task_semantics(self):
        data, flow, audit = a.load_data()
        self.assertEqual(len(data), 126091)
        self.assertEqual(data.participant_id.nunique(), 1049)
        self.assertEqual(data.task.value_counts().to_dict(), {"risk": 63144, "time": 62947})
        self.assertTrue(data.loc[data.task.eq("time"), "prob_b"].eq(1).all())
        self.assertTrue(data.loc[data.task.eq("risk"), "delay_b"].eq(0).all())
        time = data[data.task.eq("time")]
        np.testing.assert_allclose(time.delay_b, 200 - time.delay)
        self.assertTrue(time.loc[time.pic.eq("6.D.1"), "delay"].eq(10).all())
        self.assertTrue(time.loc[time.pic.eq("6.D.1"), "delay_b"].eq(190).all())
        self.assertTrue(time.loc[time.pic.eq("7.D.3"), "delay"].eq(190).all())
        self.assertTrue(time.loc[time.pic.eq("7.D.3"), "delay_b"].eq(10).all())
        self.assertGreater(time.pic.eq("6.D.1").sum(), 0)
        self.assertGreater(time.pic.eq("7.D.3").sum(), 0)
        risk = data[data.task.eq("risk")]
        np.testing.assert_allclose(risk.prob_b, risk.prob)
        np.testing.assert_array_equal(data.y, data.choice.eq(2).astype(int))
        self.assertTrue(audit["cached_screen_matches"])
        self.assertEqual(flow.loc[flow.stage.eq("exact_noncatch"), "trials"].iloc[0], 132174)


if __name__ == "__main__":
    unittest.main()
