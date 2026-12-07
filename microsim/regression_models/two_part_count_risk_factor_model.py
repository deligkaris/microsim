from microsim.regression_models.linear_probability_risk_factor_model import (
    LinearProbabilityRiskFactorModel,
)
from microsim.regression_models.rounded_linear_risk_factor_model import (
    RoundedLinearRiskFactorModel,
)


class TwoPartCountRiskFactorModel:
    """A count from two specs: whether it is above zero at all (on/off), and for people who are on,
    1 + a rounded count of further units. Stopping and starting happen only through the on/off
    spec, so the count spec's noise cannot send a person who is on back to zero."""

    def __init__(self, on_regression_model, further_regression_model, inputs):
        self._on = LinearProbabilityRiskFactorModel(on_regression_model, inputs)
        self._further = RoundedLinearRiskFactorModel(further_regression_model, inputs)

    def estimate_next_risk(self, person):
        if not self._on.estimate_next_risk(person):
            return 0
        return 1 + self._further.estimate_next_risk(person)
