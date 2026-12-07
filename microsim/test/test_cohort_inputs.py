import unittest
from types import SimpleNamespace

import numpy as np

from microsim.risk_factors.cohort_inputs import COHORT_INPUTS
from microsim.test.test_person_functions import _build_person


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


class TestNewerCohortInputs(unittest.TestCase):
    def test_age_category_covers_its_lower_edge_only(self):
        category = COHORT_INPUTS["age45to54"]
        self.assertEqual(1, category(SimpleNamespace(_age=[30, 45])))
        self.assertEqual(1, category(SimpleNamespace(_age=[54.9])))
        self.assertEqual(0, category(SimpleNamespace(_age=[55])))

    def test_age_category_by_gender_is_the_product(self):
        person = SimpleNamespace(_age=[30], _gender=2)
        self.assertEqual(2, COHORT_INPUTS["ageUnder35#gender"](person))
        self.assertEqual(0, COHORT_INPUTS["age35to44#gender"](person))

    def test_a1c_input_is_the_log_of_the_distance_above_4(self):
        self.assertAlmostEqual(
            np.log(1.5), COHORT_INPUTS["shiftLogLagA1c"](SimpleNamespace(_a1c=[5.0, 5.5]))
        )
        # values at or under 4 are read as 4.05
        self.assertAlmostEqual(
            np.log(0.05), COHORT_INPUTS["shiftLogLagA1c"](SimpleNamespace(_a1c=[3.8]))
        )

    def test_bp_medication_inputs(self):
        person = _build_person()
        person._antiHypertensiveCount = [0, 1, 3, 2]
        self.assertEqual(1, COHORT_INPUTS["lagAnyAntiHypertensive"](person))
        self.assertEqual(0.75, COHORT_INPUTS["meanLagAnyAntiHypertensive"](person))
        self.assertEqual(1, COHORT_INPUTS["lagAntiHypertensiveExtra"](person))
        self.assertEqual(0.75, COHORT_INPUTS["meanLagAntiHypertensiveExtra"](person))
        untreated = _build_person(antiHypertensiveCount=0)
        self.assertEqual(0, COHORT_INPUTS["lagAnyAntiHypertensive"](untreated))
        self.assertEqual(0, COHORT_INPUTS["lagAntiHypertensiveExtra"](untreated))

    def test_alcohol_inputs_for_a_regular_drinker(self):
        person = SimpleNamespace(_alcoholDrinksPerWeek=[0.2, 4, 0, 8])
        self.assertEqual(1, COHORT_INPUTS["lagAnyAlcohol"](person))
        self.assertEqual(0.5, COHORT_INPUTS["meanLagAnyAlcohol"](person))  # 4 and 8 of 4 years
        self.assertAlmostEqual(np.log(8), COHORT_INPUTS["logLagAlcoholAmount"](person))
        # years under 1 drink a week count as 1 in the history mean of the log amounts
        self.assertAlmostEqual(
            (np.log(4) + np.log(8)) / 4, COHORT_INPUTS["meanLogLagAlcoholAmount"](person)
        )
        self.assertEqual(0, COHORT_INPUTS["newDrinker"](person))

    def test_someone_who_stopped_keeps_the_last_drinking_amount(self):
        person = SimpleNamespace(_alcoholDrinksPerWeek=[6, 0, 0.5])
        self.assertEqual(0, COHORT_INPUTS["lagAnyAlcohol"](person))
        self.assertAlmostEqual(np.log(6), COHORT_INPUTS["logLagAlcoholAmount"](person))
        self.assertEqual(0, COHORT_INPUTS["newDrinker"](person))

    def test_someone_who_never_was_a_regular_drinker(self):
        person = SimpleNamespace(_alcoholDrinksPerWeek=[0, 0.9])
        self.assertEqual(0, COHORT_INPUTS["lagAnyAlcohol"](person))
        self.assertEqual(0, COHORT_INPUTS["meanLagAnyAlcohol"](person))
        self.assertEqual(0, COHORT_INPUTS["logLagAlcoholAmount"](person))
        self.assertEqual(0, COHORT_INPUTS["meanLogLagAlcoholAmount"](person))
        self.assertEqual(1, COHORT_INPUTS["newDrinker"](person))

    def test_every_installed_cohort_spec_has_its_inputs(self):
        # building the repositories fails when a spec coefficient has no input
        from microsim.default_treatments.default_treatment_model_repository import (
            DefaultTreatmentModelRepository,
        )
        from microsim.risk_factors.cohort_risk_model_repository import (
            CohortDynamicRiskFactorModelRepository,
        )

        CohortDynamicRiskFactorModelRepository()
        DefaultTreatmentModelRepository()


if __name__ == "__main__":
    unittest.main()
