from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel


class RoundedLinearRiskFactorModel(LinearRiskFactorModel):
    def __init__(self, regression_model, inputs):
        super(RoundedLinearRiskFactorModel, self).__init__(regression_model, inputs, False)

    # prediction + noise, rounded to a whole number, never below 0
    def estimate_next_risk(self, person):
        linearRisk = super(RoundedLinearRiskFactorModel, self).estimate_next_risk(person)
        riskWithResidual = round(linearRisk + self.draw_from_residual_distribution(person._rng))
        return riskWithResidual if riskWithResidual > 0 else 0
