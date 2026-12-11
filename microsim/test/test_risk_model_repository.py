from microsim.risk_factors.risk_model_repository import RiskModelRepository
from microsim.test.static_risk_factor_over_time_repository import DoNothingModel


class AgeBpModel:
    """A stand-in risk factor model for tests: a linear function of age, SBP and DBP, by default
    age + 0.5 x SBP + 80. Tests change `_params` to get other functions."""

    def __init__(self):
        self._params = {"age": 1.0, "sbp": 0.5, "dbp": 0, "intercept": 80}

    def estimate_next_risk(self, person):
        return (
            self._params["age"] * person._age[-1]
            + self._params["sbp"] * person._sbp[-1]
            + self._params["dbp"] * person._dbp[-1]
            + self._params["intercept"]
        )


class TestRiskModelRepository(RiskModelRepository):
    def __init__(self, nullModels=False):
        super(TestRiskModelRepository, self).__init__()

        for name in [
            "sbp",
            "dbp",
            "ldl",
            "trig",
            "a1c",
            "hdl",
            "totChol",
            "bmi",
            "waist",
            "anyPhysicalActivity",
            "statin",
            "antiHypertensiveCount",
            "afib",
            "alcoholDrinksPerWeek",
            "creatinine",
        ]:
            if nullModels:
                self.set_null_model_for_name(name)
            else:
                self.set_default_model_for_name(name)
        for name in ["age", "pvd"]:
            self.set_null_model_for_name(name)

    def set_default_model_for_name(self, name):
        self._repository[name] = AgeBpModel()

    def set_null_model_for_name(self, name):
        self._repository[name] = DoNothingModel(name)
