from microsim.common.data_loader import load_model_spec
from microsim.regression_models.logistic_risk_factor_model import LogisticRiskFactorModel
from microsim.regression_models.model_inputs import attr, indicator, last, product, race_indicator
from microsim.regression_models.regression_model import RegressionModel

_AGE, _GENDER = last("age"), attr("gender")
_PREVALENCE_INPUTS = {
    "gender": _GENDER,
    "age": _AGE,
    "squareAge": product(_AGE, _AGE),
    "age#gender": product(_AGE, _GENDER),
    "squareAge#gender": product(_AGE, _AGE, _GENDER),
    "anyAntiHypertensive": attr("any_antiHypertensive"),
    "smokingStatus[T.1]": indicator("smokingStatus", 1),
    "smokingStatus[T.2]": indicator("smokingStatus", 2),
    "raceEthnicity[T.3]": race_indicator(3),
    "raceEthnicity[T.4]": race_indicator(4),
    "raceEthnicity[T.5]": race_indicator(5),
}


class AFibPrevalenceModel(LogisticRiskFactorModel):
    """Who has atrial fibrillation when a person is created (NHANES did not record it). A logistic
    model fit on the cohort visits (microsim_inputs/cohort/afib_prevalence.py: age, gender, race,
    smoking, on BP medication), with its intercept shifted to the GBD level: the cohorts give who
    is more likely to have AFib, GBD gives how many. The yearly chance of developing AFib
    afterwards is the AFib cohort model."""

    # calibration.fit_afib_prevalence_shift: with it the survey-weighted share of NHANES 2017
    # adults with AFib equals what GBD prevalence (USA, 2019) implies for their age and gender
    # mix. test_calibration enforces agreement.
    _interceptShift = 0.4435

    def __init__(self):
        spec = load_model_spec("afibPrevalenceCohortModel")
        spec["coefficients"]["Intercept"] += self._interceptShift
        super().__init__(RegressionModel(**spec), _PREVALENCE_INPUTS)

    def get_risk_for_person(self, person):
        """The chance that this person has AFib."""
        return super().estimate_next_risk(person)

    def estimate_next_risk(self, person):
        return person._rng.uniform() < self.get_risk_for_person(person)
