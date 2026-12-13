"""Fits the 16 cohort models microsim uses."""

import numpy as np

import microsim_inputs.cohort.fit as fitModule
from microsim_inputs.cohort.fit import (
    A1C_SHIFT,
    BANDS_A1C,
    BANDS_BP,
    BANDS_TEN,
    FIRST_YEAR,
    MIN_GAP_YEARS,
    REGULAR_DRINKER,
    STAYS_ON,
    addStartColumnsCurrent,
    asSpec,
    buildPairs,
    cap,
    countToSpec,
    fitAR,
    fitARCategories,
    fitARStraightAge,
    fitCountChain,
    fitOnsetChain,
    fitProbitCategories,
    fitProbitChain,
    lagName,
    meanName,
    toSpec,
)


def fit_models(imputedData):
    """imputedData: the table from prepare.prepare. Returns {model name: spec}."""
    # [current models 2/3] fit the 16 models microsim uses
    currentData = addStartColumnsCurrent(imputedData)
    currentSpecs = {}
    fitModule.GENDER_AGE = False

    # SBP, DBP: log scale; own last value, own history mean; age in categories, each also
    # multiplied
    # by gender
    for v in ("sbp", "dbp"):
        p = buildPairs(currentData, v)
        currentSpecs["log" + cap(v)] = fitARCategories(
            p,
            p[lagName(v)].to_numpy(float),
            p.yEnd.to_numpy(float),
            lagName(v),
            {meanName(v): p[meanName(v)].to_numpy(float)},
            BANDS_BP,
            byGender=True,
        )

    # HDL: log scale, no age term (HDL does not vary with age; an age term picks up the rise of HDL
    # over calendar time)
    p = buildPairs(currentData, "hdl")
    currentSpecs["hdl"] = fitARCategories(
        p,
        p[lagName("hdl")].to_numpy(float),
        p.yEnd.to_numpy(float),
        lagName("hdl"),
        {meanName("hdl"): p[meanName("hdl")].to_numpy(float)},
    )

    # A1c: log(A1c - 4); last value only (no own history mean: A1c is measured at few
    # visits); age in
    # categories; diabetes = A1c ever 6.5+
    p = buildPairs(currentData, "a1c")

    def shiftLog(y):
        """log(A1c - 4), with values under 4.05 read as 4.05."""
        return np.log(np.clip(y, A1C_SHIFT + 0.05, None) - A1C_SHIFT)

    currentSpecs["a1c"] = fitARCategories(
        p,
        shiftLog(p.lagA1c.to_numpy(float)),
        shiftLog(p.yEnd.to_numpy(float)),
        "shiftLogLagA1c",
        {"diabetes": p.everDm.to_numpy(float)},
        BANDS_A1C,
    )

    # triglycerides (log) and LDL: the base form, on pairs at least MIN_GAP_YEARS apart
    for v in ("trig", "ldl"):
        p = buildPairs(currentData, v)
        currentSpecs[v] = toSpec(
            fitAR(p[p.n >= MIN_GAP_YEARS].reset_index(drop=True), v, [], verbose=False), v
        )

    # creatinine (log), total cholesterol, BMI, waist: the base form, all pairs
    for v in ("creatinine", "totChol", "bmi", "waist"):
        currentSpecs[v] = toSpec(fitAR(buildPairs(currentData, v), v, [], verbose=False), v)

    # physical activity: all studies, exported at ARIC's level (ARIC is the reference study of the
    # fit) instead of the average study
    v = "anyPhysicalActivity"
    fit = fitProbitChain(buildPairs(currentData, v), v, [], verbose=False)
    assert "study_aric" not in fit["studyNames"]
    co = {k: float(x) for k, x in fit["beta"].items() if not k.startswith("study_")}
    co["Intercept"] += 0.5  # microsim turns on when predictor + noise > 0.5
    currentSpecs[v] = asSpec(co, 1.0)

    # statin: pairs starting in FIRST_YEAR or later, age in ten-year categories
    p = buildPairs(currentData, "statin")
    currentSpecs["statin"] = fitProbitCategories(
        p[p.cal >= FIRST_YEAR].reset_index(drop=True), "statin", BANDS_TEN
    )

    # BP medication, two models, pairs starting in FIRST_YEAR or later, both with the last
    # SBP and DBP
    CNT, ANY, EXTRA = "antiHypertensiveCount", "anyAntiHypertensive", "antiHypertensiveExtra"
    p = buildPairs(currentData, CNT)
    p = p[p.cal >= FIRST_YEAR].reset_index(drop=True)
    c0, c1 = p[lagName(CNT)].round().to_numpy(), p.yEnd.round().to_numpy()
    fitModule.WITH_BP_TERMS = True
    # 1. on any BP medication, yes/no; a person starts or stops only through this model
    p1 = p.copy()
    p1[lagName(ANY)], p1["yEnd"] = (c0 >= 1) * 1.0, (c1 >= 1) * 1.0
    currentSpecs[ANY] = fitProbitCategories(p1, ANY, BANDS_TEN)
    # 2. number of drugs beyond the first, on pairs treated at both visits: a treated person
    # takes 1
    # + a rounded count
    both = (c0 >= 1) & (c1 >= 1)
    p2 = p[both].reset_index(drop=True)
    p2[lagName(EXTRA)], p2["yEnd"] = c0[both] - 1, c1[both] - 1
    currentSpecs[EXTRA] = countToSpec(fitCountChain(p2, EXTRA, [], verbose=False), EXTRA)
    fitModule.WITH_BP_TERMS = False

    # alcohol, two models (added 2026-12-07). A person under REGULAR_DRINKER drinks a week is
    # "not a
    # regular drinker" and is recorded as 0 by Microsim
    ALC, ANY_ALC = "alcoholDrinksPerWeek", "anyAlcohol"
    drinks = currentData[ALC].astype(float)
    # share of past visits as a regular drinker
    currentData["meanLagAnyAlcohol"] = (
        (drinks >= REGULAR_DRINKER)
        .astype(float)
        .groupby(currentData.id)
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )
    # past mean of the log amounts
    currentData["meanLogAlcoholAmount"] = (
        np.log(drinks.clip(lower=REGULAR_DRINKER))
        .groupby(currentData.id)
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )
    # amount the last time a regular drinker, up to this visit
    currentData["lastDrinkingAmount"] = (
        drinks.where(drinks >= REGULAR_DRINKER).groupby(currentData.id).ffill()
    )
    p = buildPairs(currentData, ALC)
    wasDrinker, isDrinker = (
        p[lagName(ALC)].to_numpy(float) >= REGULAR_DRINKER,
        p.yEnd.to_numpy(float) >= REGULAR_DRINKER,
    )
    # 1. regular drinker yes/no, exported at the average study
    p1 = p.copy()
    p1[lagName(ANY_ALC)], p1["yEnd"] = wasDrinker * 1.0, isDrinker * 1.0
    fit = fitProbitChain(p1, ANY_ALC, [], verbose=False)
    co = {k: float(x) for k, x in fit["beta"].items() if not k.startswith("study_")}
    # +0.5: microsim turns on when predictor + noise > 0.5
    co["Intercept"] += 0.5 + sum(fit["studyShare"][s] * fit["beta"][s] for s in fit["studyNames"])
    currentSpecs[ANY_ALC] = asSpec(co, 1.0)
    # 2. the amount (log scale), on pairs of regular drinkers at both visits. In Microsim the last
    # value is the amount
    # the last time the person was a regular drinker, so someone who resumes drinking starts from
    # that amount
    p2 = p[wasDrinker & isDrinker].reset_index(drop=True)
    amount = fitARStraightAge(
        p2,
        np.log(p2[lagName(ALC)].to_numpy(float)),
        np.log(p2.yEnd.to_numpy(float)),
        "logLagAlcoholAmount",
        {"meanLogLagAlcoholAmount": p2.meanLogAlcoholAmount.to_numpy(float)},
    )
    # people who become regular drinkers for the first time start lower: the mean difference
    # between
    # their observed log amount
    # and what the amount model gives them (last value and history mean at
    # log(REGULAR_DRINKER) = 0)
    firstTime = p[p.lastDrinkingAmount.isna().to_numpy() & isDrinker]
    c = amount["coefficients"]
    predicted = (
        c["Intercept"]
        + c["gender"] * firstTime.gender.to_numpy(float)
        + c["age"] * firstTime.ageEnd.to_numpy(float)
        + sum(
            c[f"raceEthnicity[T.{lev}]"]
            * (firstTime.raceEthnicity.astype(str) == lev).to_numpy(float)
            for lev in ["3", "4", "5"]
        )
        + sum(
            c[f"smokingStatus[T.{lev}]"]
            * (firstTime.smokingStatus.astype(str) == lev).to_numpy(float)
            for lev in ["1", "2"]
        )
    )
    c["newDrinker"] = float((np.log(firstTime.yEnd.to_numpy(float)) - predicted).mean())
    amount["coefficient_standard_errors"]["newDrinker"] = float("nan")
    currentSpecs["alcoholAmount"] = amount

    # AFib: for people without it, the chance of having it next year. Nobody in the cohorts is
    # without AFib at a visit after having it, so it is permanent: only pairs starting without
    # it are used, and the own last value gets the coefficient that keeps it on. Age: a line
    # whose slope changes at AFIB_AGE_KNOT (the rise slows at the oldest ages), each age term
    # also times gender (the gap between men and women narrows with age)
    fit = fitOnsetChain(afibPairs(currentData), "afib", [AFIB_AGE_KNOT], byGender=True)
    co = {k: float(x) for k, x in fit["beta"].items() if not k.startswith("study_")}
    # +0.5: microsim turns on when predictor + noise > 0.5
    co["Intercept"] += float(
        0.5 + sum(fit["studyShare"][s] * fit["beta"][s] for s in fit["studyNames"])
    )
    co[lagName("afib")] = STAYS_ON
    currentSpecs["afib"] = asSpec(co, 1.0)

    return currentSpecs


AFIB_AGE_KNOT = 75


def afibPairs(currentData):
    """The pairs of visits the AFib model is fit on: AFib recorded at both, without it at the
    first. currentData: a table with the start columns (fit.addStartColumnsCurrent)."""
    p = buildPairs(currentData, "afib")
    return p[p[lagName("afib")] == 0].reset_index(drop=True)
