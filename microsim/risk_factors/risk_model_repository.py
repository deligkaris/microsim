from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel
from microsim.regression_models.linear_probability_risk_factor_model import (
    LinearProbabilityRiskFactorModel,
)
from microsim.regression_models.two_part_amount_risk_factor_model import (
    TwoPartAmountRiskFactorModel,
)
from microsim.regression_models.two_part_count_risk_factor_model import (
    TwoPartCountRiskFactorModel,
)
from microsim.common.data_loader import load_regression_model
from microsim.risk_factors.risk_factor_bounds import RiskFactorBounds
from microsim.risk_factors.cohort_inputs import COHORT_INPUTS


class BoundedRiskFactorModel:
    """Applies RiskFactorBounds to the wrapped model's prediction, adult/child chosen by person
    age."""

    def __init__(self, name, model):
        self._name = name
        self._model = model

    def estimate_next_risk(self, person):
        return RiskFactorBounds.apply_to_person(
            self._name, self._model.estimate_next_risk(person), person
        )


class RiskModelRepository:
    """The _initialize_* helpers load cohort specs, so their models use COHORT_INPUTS."""

    def __init__(self):
        self._repository = {}

    def get_model(self, name):
        return BoundedRiskFactorModel(name, self._repository[name])

    def _initialize_linear_risk_model(self, referenceName, modelName, log=False, logShift=0.0):
        model = load_regression_model(modelName)
        # annual specs: the residual SD is the year-to-year noise, drawn every year
        self._repository[referenceName] = LinearRiskFactorModel(
            model, COHORT_INPUTS, log, draw_residual=True, log_shift=logShift
        )

    def _initialize_linear_probability_risk_model(self, referenceName, modelName):
        model = load_regression_model(modelName)
        self._repository[referenceName] = LinearProbabilityRiskFactorModel(model, COHORT_INPUTS)

    def _initialize_two_part_count_risk_model(self, referenceName, onModelName, furtherModelName):
        self._repository[referenceName] = TwoPartCountRiskFactorModel(
            load_regression_model(onModelName),
            load_regression_model(furtherModelName),
            COHORT_INPUTS,
        )

    def _initialize_two_part_amount_risk_model(
        self, referenceName, onModelName, amountModelName, minimum
    ):
        self._repository[referenceName] = TwoPartAmountRiskFactorModel(
            load_regression_model(onModelName),
            load_regression_model(amountModelName),
            COHORT_INPUTS,
            minimum,
        )
