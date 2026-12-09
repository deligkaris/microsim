"""Turns the imputed table into the table the models are fit on."""

import numpy as np


def pastMean(df, col):
    """Mean of this person's values of col up to this row; no future visits."""
    return df.groupby("id")[col].expanding().mean().reset_index(level=0, drop=True)


def prepare(imputation):
    """imputation: what impute.impute returns. Returns imputedData: one row per person and
    visit, sorted by person and age, with the categories rebuilt, a flag per risk factor saying
    whether it was measured (obsX) and the last value and history mean columns."""
    imputedCohort, cohort = imputation["imputedCohort"], imputation["cohort"]
    raceCodes, studyDummies = imputation["raceCodes"], imputation["studyDummies"]
    studyMap = imputation["studyMap"]

    imputedData = imputedCohort.data.copy()
    # MICE keeps row order, so id can be re-attached by position
    assert len(imputedData) == len(cohort)
    imputedData["id"] = cohort["id"].to_numpy()
    imputedData["raceEthnicity"] = raceCodes.astype(int).astype(str)  # codes '2'-'5'
    imputedData = imputedData.drop(columns=list(studyDummies.columns))

    # the models are fit on outcomes that were measured, not imputed
    OUT = [
        "a1c",
        "hdl",
        "totChol",
        "bmi",
        "ldl",
        "trig",
        "waist",
        "anyPhysicalActivity",
        "antiHypertensiveCount",
        "statin",
        "afib",
        "alcoholDrinksPerWeek",
        "creatinine",
        "sbp",
        "dbp",
    ]
    for v in OUT:  # True where the outcome was measured, not imputed
        imputedData["obs" + v[0].upper() + v[1:]] = cohort[v].notna().to_numpy()

    imputedData = imputedData.sort_values(["id", "age"]).reset_index(drop=True)

    # MICE copies observed 0/1/2
    imputedData["smokingStatus"] = imputedData.smokingStatus.round().astype(int).astype(str)
    # reattach the studyname
    imputedData = imputedData.merge(studyMap, on="id", how="left")
    imputedData.drop(columns=list(imputedData.filter(regex=r"^raceEth\d")), inplace=True)
    # drop the mean variables (they were partially imputed)
    imputedData.drop(list(imputedData.filter(regex="mean")), axis="columns", inplace=True)

    # rebuild the mean variables off the imputed values
    allFactorsImputation = [
        "a1c",
        "hdl",
        "totChol",
        "bmi",
        "ldl",
        "trig",
        "glucosef",
        "waist",
        "anyPhysicalActivity",
        "antiHypertensiveCount",
        "statin",
        "afib",
        "alcoholDrinksPerWeek",
        "creatinine",
    ]
    logFactorsImputation = ["dbp", "sbp"]

    for factor in allFactorsImputation:
        newVarName = "lag" + factor[0].upper() + factor[1:]
        imputedData[newVarName] = imputedData.groupby(["id"])[factor].shift(1)
        # use past mean only
        imputedData["mean" + newVarName[0].upper() + newVarName[1:]] = pastMean(
            imputedData, newVarName
        )

    for factor in logFactorsImputation:
        newVarName = "lag" + factor[0].upper() + factor[1:]
        logLagName = "log" + newVarName[0].upper() + newVarName[1:]
        logName = "log" + factor[0].upper() + factor[1:]

        # floor values <= 1 (log <= 0) at the smallest value above 1
        floor = imputedData.loc[imputedData[factor] > 1, factor].min()
        safe = imputedData[factor].clip(lower=floor)

        imputedData[newVarName] = imputedData.groupby("id")[factor].shift(1)

        imputedData[logName] = np.log(safe)
        imputedData[logLagName] = np.log(safe.groupby(imputedData["id"]).shift(1))
        # use past mean
        imputedData["mean" + logLagName[0].upper() + logLagName[1:]] = pastMean(
            imputedData, logLagName
        )

    imputedData.raceEthnicity = imputedData.raceEthnicity.astype("category")
    imputedData.smokingStatus = imputedData.smokingStatus.astype("category")
    imputedData.sort_values(by=["id", "age"], inplace=True)

    imputedData["after55Age"] = (imputedData["age"] - 55).clip(lower=0)
    return imputedData
