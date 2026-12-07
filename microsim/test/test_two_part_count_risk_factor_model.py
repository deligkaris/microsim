import unittest
from types import SimpleNamespace

import numpy as np

from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel
from microsim.regression_models.model_inputs import last
from microsim.regression_models.regression_model import RegressionModel
from microsim.regression_models.two_part_amount_risk_factor_model import (
    TwoPartAmountRiskFactorModel,
)
from microsim.regression_models.two_part_count_risk_factor_model import (
    TwoPartCountRiskFactorModel,
)


def _spec(intercept, sd, **coefficients):
    coefficients = {"Intercept": intercept, **coefficients}
    return RegressionModel(coefficients, {k: 0 for k in coefficients}, 0.0, sd)


class TestTwoPartCountRiskFactorModel(unittest.TestCase):
    def setUp(self):
        self.person = SimpleNamespace(_count=[2], _rng=np.random.default_rng(1))
        self.inputs = {"lagCount": last("count")}

    def test_off_means_zero_whatever_the_count_spec_says(self):
        model = TwoPartCountRiskFactorModel(_spec(-10, 1), _spec(5, 0.1), self.inputs)
        self.assertEqual(0, model.estimate_next_risk(self.person))

    def test_on_is_one_plus_the_further_units(self):
        model = TwoPartCountRiskFactorModel(_spec(10, 1), _spec(0, 0.01, lagCount=1), self.inputs)
        self.assertEqual(3, model.estimate_next_risk(self.person))

    def test_on_never_falls_below_one(self):
        model = TwoPartCountRiskFactorModel(_spec(10, 1), _spec(-5, 0.5), self.inputs)
        self.assertEqual({1}, {model.estimate_next_risk(self.person) for _ in range(200)})


class TestTwoPartAmountRiskFactorModel(unittest.TestCase):
    def setUp(self):
        self.person = SimpleNamespace(_rng=np.random.default_rng(1))

    def _model(self, onIntercept, logAmount, sd=0.0):
        return TwoPartAmountRiskFactorModel(_spec(onIntercept, 1), _spec(logAmount, sd), {}, 1)

    def test_off_means_zero(self):
        self.assertEqual(0, self._model(-10, np.log(5)).estimate_next_risk(self.person))

    def test_on_is_the_amount_from_the_log_scale(self):
        self.assertAlmostEqual(5, self._model(10, np.log(5)).estimate_next_risk(self.person))

    def test_on_never_falls_below_the_minimum(self):
        model = self._model(10, np.log(0.2), sd=1.0)
        amounts = [model.estimate_next_risk(self.person) for _ in range(200)]
        self.assertEqual(1, min(amounts))
        self.assertGreater(max(amounts), 1)

    def test_installed_alcohol_model_gives_zero_or_at_least_one_drink(self):
        from microsim.risk_factors.cohort_risk_model_repository import (
            CohortDynamicRiskFactorModelRepository,
        )
        from microsim.test.test_person_functions import _build_person

        model = CohortDynamicRiskFactorModelRepository().get_model("alcoholDrinksPerWeek")
        person = _build_person()
        person._alcoholDrinksPerWeek = [0.3, 5.0]
        amounts = [model.estimate_next_risk(person) for _ in range(300)]
        self.assertTrue(all(amount == 0 or amount >= 1 for amount in amounts))
        self.assertTrue(0 < sum(amount == 0 for amount in amounts) < 300)


class TestLogShift(unittest.TestCase):
    def test_log_model_adds_the_shift_back(self):
        model = LinearRiskFactorModel(_spec(np.log(1.5), 0), {}, log_transform=True, log_shift=4)
        self.assertAlmostEqual(5.5, model.estimate_next_risk(SimpleNamespace()))


if __name__ == "__main__":
    unittest.main()
