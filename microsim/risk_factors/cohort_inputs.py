"""Inputs of the cohort risk factor and treatment specs (data/*CohortModelSpec.json)."""

from microsim.regression_models.model_inputs import (
    attr,
    indicator,
    last,
    log_last,
    mean,
    mean_log,
    race_indicator,
)

# every cohort spec has a lag<X> and a meanLag<X> term for each of these
_HISTORIES = [
    "a1c",
    "hdl",
    "ldl",
    "trig",
    "totChol",
    "bmi",
    "waist",
    "anyPhysicalActivity",
    "afib",
    "alcoholDrinksPerWeek",
    "creatinine",
    "antiHypertensiveCount",
    "statin",
]


def _after_55_age(person):
    # the DBP model's age knot, (age - 55).clip(lower=0) in the notebook
    return max(person._age[-1] - 55, 0)


COHORT_INPUTS = {
    "age": last("age"),
    "after55Age": _after_55_age,
    "gender": attr("gender"),
    "raceEthnicity[T.3]": race_indicator(3),
    "raceEthnicity[T.4]": race_indicator(4),
    "raceEthnicity[T.5]": race_indicator(5),
    "smokingStatus[T.1]": indicator("smokingStatus", 1),
    "smokingStatus[T.2]": indicator("smokingStatus", 2),
    "logLagSbp": log_last("sbp"),
    "logLagDbp": log_last("dbp"),
    # the notebook's meanLag terms average all earlier visits (pastMean), so: the history mean
    "meanLogLagSbp": mean_log("sbp"),
    "meanLogLagDbp": mean_log("dbp"),
}
for _rf in _HISTORIES:
    _name = _rf[0].upper() + _rf[1:]
    COHORT_INPUTS["lag" + _name] = last(_rf)
    COHORT_INPUTS["meanLag" + _name] = mean(_rf)
