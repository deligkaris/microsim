from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel


class LinearProbabilityRiskFactorModel(LinearRiskFactorModel):
    def __init__(self, regression_model, inputs):
        super(LinearProbabilityRiskFactorModel, self).__init__(regression_model, inputs, False)

    # on when prediction + noise > 0.5. The annual cohort specs have noise SD 1 and the 0.5 already
    # in the intercept, so this is a probit: P(on) = Phi(prediction - 0.5)
    def estimate_next_risk(self, person):
        linearRisk = super(LinearProbabilityRiskFactorModel, self).estimate_next_risk(person)
        riskWithResidual = linearRisk + self.draw_from_residual_distribution(person._rng)
        return riskWithResidual > 0.5
