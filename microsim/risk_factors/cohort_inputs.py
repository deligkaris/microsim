"""Inputs of the cohort risk factor and treatment specs (data/*CohortModelSpec.json)."""

import numpy as np

from microsim.regression_models.model_inputs import (
    age_above,
    age_between,
    attr,
    indicator,
    last,
    log_last,
    log_last_above,
    mean,
    mean_log,
    product,
    race_indicator,
)

# lag<X> (last value) and meanLag<X> (history mean) inputs exist for each of these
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


# A1c is modeled as log(A1c - 4); the input and the model must use the same value
A1C_LOG_SHIFT = 4


# alcohol, two specs: regular drinker yes/no; for regular drinkers, the amount
REGULAR_DRINKER = 1  # drinks per week from which a person counts as a regular drinker


def _regular_drinker(person):
    return 1 if person._alcoholDrinksPerWeek[-1] >= REGULAR_DRINKER else 0


def _regular_drinker_share(person):
    # share of the person's past years as a regular drinker
    return np.mean(np.asarray(person._alcoholDrinksPerWeek) >= REGULAR_DRINKER)


def _log_last_drinking_amount(person):
    # the amount the last time the person was a regular drinker: someone who resumes drinking
    # starts from it; for someone who never was, log(REGULAR_DRINKER)
    for drinks in reversed(person._alcoholDrinksPerWeek):
        if drinks >= REGULAR_DRINKER:
            return np.log(drinks)
    return np.log(REGULAR_DRINKER)


def _mean_log_amount(person):
    # history mean of the log amounts; years as a non-drinker count as REGULAR_DRINKER
    return np.mean(np.log(np.maximum(person._alcoholDrinksPerWeek, REGULAR_DRINKER)))


def _new_drinker(person):
    # 1 if the person has never been a regular drinker: first-time drinkers start lower
    return 1 if max(person._alcoholDrinksPerWeek) < REGULAR_DRINKER else 0


def _treated_share(person):
    # share of the person's past years on any BP medication
    return np.mean(np.asarray(person._antiHypertensiveCount) >= 1)


def _further_drugs(person):
    # BP medications beyond the first
    return max(person._antiHypertensiveCount[-1] - 1, 0)


def _mean_further_drugs(person):
    # past mean of the BP medications beyond the first
    return np.mean(np.clip(np.asarray(person._antiHypertensiveCount) - 1, 0, None))


# One table for all cohort models: each coefficient name in the spec files maps to a small
# function of a person. Each year a model sums coefficient x function(person) over its own terms
COHORT_INPUTS = {
    "age": last("age"),
    "gender": attr("gender"),
    "raceEthnicity[T.3]": race_indicator(3),
    "raceEthnicity[T.4]": race_indicator(4),
    "raceEthnicity[T.5]": race_indicator(5),
    "smokingStatus[T.1]": indicator("smokingStatus", 1),
    "smokingStatus[T.2]": indicator("smokingStatus", 2),
    # log scale above the shift: the noise grows with the distance above it
    "shiftLogLagA1c": log_last_above("a1c", A1C_LOG_SHIFT),
    # A1c term: 1 once A1c has ever been 6.5+ (person._diabetes).
    # Pro: people stay high once there (6 y: 75% vs 75% in the cohorts, 63% without) and A1c keeps
    # rising after 65. Con: the model still sends too many healthy people over 6.5 and the term
    # keeps them there: 18 y share at 6.5+ is 16.6% vs 13.7% in NHANES 2017 (14.5% without),
    # mostly at ages 56-75
    "diabetes": attr("diabetes"),
    # BP medication, two models (on any; for treated people, drugs beyond the first): last year
    # and history for each
    "lagAnyAntiHypertensive": attr("any_antiHypertensive"),
    "meanLagAnyAntiHypertensive": _treated_share,
    "lagAntiHypertensiveExtra": _further_drugs,
    "meanLagAntiHypertensiveExtra": _mean_further_drugs,
    # alcohol, two models (regular drinker yes/no; for drinkers, the amount): last year and
    # history for each, plus newDrinker (first-time drinkers start lower)
    "lagAnyAlcohol": _regular_drinker,
    "meanLagAnyAlcohol": _regular_drinker_share,
    "logLagAlcoholAmount": _log_last_drinking_amount,
    "meanLogLagAlcoholAmount": _mean_log_amount,
    "newDrinker": _new_drinker,
}
# age categories, 1 if the age is in [low, high); the category left out of a spec is its reference
_AGE_CATEGORIES = {
    # SBP, DBP (reference 55-64)
    "ageUnder35": (0, 35),
    "age35to44": (35, 45),
    "age45to54": (45, 55),
    "age65to74": (65, 75),
    "age75plus": (75, 200),
    # A1c (reference 55-64): this one and age45to54, age65to74, age75plus above
    "ageUnder45": (0, 45),
    # statin and on any BP medication (reference 50-59)
    "ageUnder40": (0, 40),
    "age40to49": (40, 50),
    "age60to69": (60, 70),
    "age70to79": (70, 80),
    "age80plus": (80, 200),
}
for _name, (_low, _high) in _AGE_CATEGORIES.items():
    COHORT_INPUTS[_name] = age_between(_low, _high)
# SBP, DBP: age category x gender. Gender is coded 1 (men), 2 (women), so the product is 0, 1 or 2
for _name in ("ageUnder35", "age35to44", "age45to54", "age65to74", "age75plus"):
    COHORT_INPUTS[_name + "#gender"] = product(COHORT_INPUTS[_name], attr("gender"))
# AFib: the age slope changes at 75, and each age term also enters times gender
COHORT_INPUTS["after75Age"] = age_above(75)
for _name in ("age", "after75Age"):
    COHORT_INPUTS[_name + "#gender"] = product(COHORT_INPUTS[_name], attr("gender"))
# the notebook's meanLag terms average all earlier visits (pastMean), so: the history mean
for _rf in ("sbp", "dbp", "hdl", "trig", "creatinine"):  # modeled on the log scale
    _name = _rf[0].upper() + _rf[1:]
    COHORT_INPUTS["logLag" + _name] = log_last(_rf)
    COHORT_INPUTS["meanLogLag" + _name] = mean_log(_rf)
for _rf in _HISTORIES:
    _name = _rf[0].upper() + _rf[1:]
    COHORT_INPUTS["lag" + _name] = last(_rf)
    COHORT_INPUTS["meanLag" + _name] = mean(_rf)
