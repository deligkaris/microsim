"""Inputs of the cohort risk factor and treatment specs (data/*CohortModelSpec.json)."""

from microsim.regression_models.model_inputs import attr, indicator, last, log_last, race_indicator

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

COHORT_INPUTS = {
    "age": last("age"),
    "gender": attr("gender"),
    "raceEthnicity[T.3]": race_indicator(3),
    "raceEthnicity[T.4]": race_indicator(4),
    "raceEthnicity[T.5]": race_indicator(5),
    "smokingStatus[T.1]": indicator("smokingStatus", 1),
    "smokingStatus[T.2]": indicator("smokingStatus", 2),
    "logLagSbp": log_last("sbp"),
    "logLagDbp": log_last("dbp"),
    # mean terms get the latest value, not the history mean (known bug, kept until its own fix)
    "meanLogLagSbp": log_last("sbp"),
    "meanLogLagDbp": log_last("dbp"),
}
for _rf in _HISTORIES:
    _name = _rf[0].upper() + _rf[1:]
    COHORT_INPUTS["lag" + _name] = last(_rf)
    COHORT_INPUTS["meanLag" + _name] = last(_rf)
