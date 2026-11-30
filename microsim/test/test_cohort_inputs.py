import unittest
from types import SimpleNamespace

import numpy as np

from microsim.risk_factors.cohort_inputs import COHORT_INPUTS


class TestCohortInputs(unittest.TestCase):
    def setUp(self):
        self.person = SimpleNamespace(_hdl=[40, 50, 90], _sbp=[100.0, 120.0, 140.0])

    def test_lag_is_the_latest_value(self):
        self.assertEqual(90, COHORT_INPUTS["lagHdl"](self.person))

    def test_mean_lag_averages_the_whole_history(self):
        # the notebook's pastMean averages all earlier visits
        self.assertEqual(60, COHORT_INPUTS["meanLagHdl"](self.person))

    def test_mean_log_lag_is_the_mean_of_the_logs(self):
        self.assertAlmostEqual(
            np.mean(np.log([100.0, 120.0, 140.0])), COHORT_INPUTS["meanLogLagSbp"](self.person)
        )
        self.assertAlmostEqual(np.log(140.0), COHORT_INPUTS["logLagSbp"](self.person))


if __name__ == "__main__":
    unittest.main()
