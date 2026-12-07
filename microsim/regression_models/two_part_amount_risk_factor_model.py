from microsim.regression_models.linear_probability_risk_factor_model import (
    LinearProbabilityRiskFactorModel,
)
from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel


class TwoPartAmountRiskFactorModel:
    """An amount from two specs: whether it is above zero at all (on/off), and for people who are
    on, the amount, modeled on the log scale and never below minimum. People who are off get 0."""

    def __init__(self, on_regression_model, amount_regression_model, inputs, minimum):
        self._on = LinearProbabilityRiskFactorModel(on_regression_model, inputs)
        self._amount = LinearRiskFactorModel(
            amount_regression_model, inputs, log_transform=True, draw_residual=True
        )
        self._minimum = minimum

    def estimate_next_risk(self, person):
        if not self._on.estimate_next_risk(person):
            return 0
        return max(self._amount.estimate_next_risk(person), self._minimum)
