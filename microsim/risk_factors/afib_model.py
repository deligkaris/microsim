from microsim.common.data_loader import load_regression_model
from microsim.regression_models.logistic_risk_factor_model import LogisticRiskFactorModel
from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel
from microsim.regression_models.model_inputs import attr, indicator, last
from microsim.risk_factors.cohort_inputs import COHORT_INPUTS

_PREVALENCE_INPUTS = {
    **{
        rf: last(rf)
        for rf in ["a1c", "age", "anyPhysicalActivity", "bmi", "dbp", "hdl", "ldl", "sbp"]
        + ["totChol", "trig", "waist"]
    },
    "gender": attr("gender"),
    "education[T.3]": indicator("education", 3),
    "education[T.4]": indicator("education", 4),
    "education[T.5]": indicator("education", 5),
    "smokingStatus[T.1]": indicator("smokingStatus", 1),
    "smokingStatus[T.2]": indicator("smokingStatus", 2),
}


# the intercept of this model was modified in order to have agreement with the 2019 global burden
# of disease data
# optimization of the intercept was performed on the afibModelRecalibrations notebook
class AFibPrevalenceModel(LogisticRiskFactorModel):
    def __init__(self):
        super().__init__(load_regression_model("BaselineAFibModel"), _PREVALENCE_INPUTS)

    def estimate_next_risk(self, person):
        return person._rng.uniform() < super().estimate_next_risk(person)


# moved away from linear probability risk factor model because this approach gives the least
# absolute deviations in afib versus the
# global burden of disease data
# the intercept and age coefficient of the cohort afib model were modified to fit the gbd data
# note that the riskWithResidual is not bounded by 0, 1 but the rng.uniform is
class AFibIncidenceModel(LinearRiskFactorModel):
    def __init__(self):
        regression_model = load_regression_model("afibCohortModel")
        super().__init__(regression_model, COHORT_INPUTS, False)

    def estimate_next_risk(self, person):
        linearRisk = super().estimate_next_risk(person)
        riskWithResidual = linearRisk + self.draw_from_residual_distribution(person._rng)
        return person._rng.uniform() < riskWithResidual
