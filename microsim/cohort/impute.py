"""Fills the missing values of the cohort table with MICE."""

import numpy as np
import pandas as pd
import statsmodels.imputation.mice as mice

SEED = 20261201  # fixed seed, so a rerun gives the same imputed values and the same models


def impute(cohort, completeCohort, verbose=False):
    """Missing values are filled with chained equations (MICE, 20 cycles): each variable with
    missing values is predicted from all the others. The study enters as dummies; triglycerides,
    glucose, A1c and creatinine are imputed on the log scale; a variable with fewer than 50
    measured rows in a study gets no shift for that study. The seed is fixed.

    cohort: the table from corrections.to_cohort_table; completeCohort: the visit table it
    was made from (for the 'on BP medication' answer). Returns a dict with
      imputedCohort  the MICE data after 20 cycles (imputedCohort.data is the filled table)
      cohort         the table that went in, before the imputation (sorted, with age)
      miceData       the same without id, skewed variables on the log scale
      studyMap, studyDummies, raceCodes  kept aside to rebuild the categories afterwards"""
    studyMap = cohort[["id", "studyname"]].drop_duplicates()  # save the pairing
    studyDummies = pd.get_dummies(
        cohort["studyname"].str.strip("b'"), prefix="study", drop_first=True
    ).astype(float)
    # study enters MICE as dummies (ARIC = reference)
    cohort = pd.concat([cohort.drop(columns="studyname"), studyDummies], axis=1)

    # who answered 'on BP medication', in the row order used below
    treatedBP = (
        completeCohort.htntx.reindex(cohort.sort_values(["id", "daysfromvisit1"]).index) == 1
    ).to_numpy()
    cohort = cohort.sort_values(["id", "daysfromvisit1"]).reset_index(drop=True)
    allFactorsImputation = [
        "a1c",
        "hdl",
        "totChol",
        "bmi",
        "dbp",
        "sbp",
        "ldl",
        "trig",
        "glucosef",
        "waist",
        "anyPhysicalActivity",
        "afib",
        "antiHypertensiveCount",
        "statin",
        "alcoholDrinksPerWeek",
        "creatinine",
    ]
    lagVars = []
    # the person's mean of the earlier values of each risk factor is a predictor
    for factor in allFactorsImputation:
        newVarName = "lag" + factor[0].upper() + factor[1:]
        lagVars.append(newVarName)
        cohort[newVarName] = cohort.groupby(["id"])[factor].shift(1)
        cohort = cohort.join(
            other=cohort.groupby(["id"])[newVarName].mean(), on="id", rsuffix="mean"
        )
        cohort.rename(
            columns={newVarName + "mean": "mean" + newVarName[0].upper() + newVarName[1:]},
            inplace=True,
        )
    cohort.drop(lagVars, axis="columns", inplace=True)
    cohort["age"] = cohort.baseAge + cohort.daysfromvisit1 / 365
    # kept aside; MICE gets one dummy fewer (all four always sum to 1)
    raceCodes = cohort["raceEthnicity"].to_numpy()
    cohort = pd.concat(
        [cohort, pd.get_dummies(cohort["raceEthnicity"], prefix="raceEth", drop_first=True)],
        axis=1,
    )
    cohort.drop(
        ["baseAge", "daysfromvisit1", "visitcounter", "raceEthnicity"],
        axis="columns",
        inplace=True,
    )
    cohort.rename(
        columns={
            "raceEth_2": "raceEth2",
            "raceEth_3": "raceEth3",
            "raceEth_4": "raceEth4",
            "raceEth_5": "raceEth5",
            "smoke_0.0": "smoke0",
            "smoke_1.0": "smoke1",
            "smoke_2.0": "smoke2",
            "educ_1.0": "educ1",
            "educ_2.0": "educ2",
            "educ_3.0": "educ3",
            "educ_4.0": "educ4",
            "educ_5.0": "educ5",
        },
        inplace=True,
    )

    LOG_VARS = ["trig", "glucosef", "a1c", "creatinine"]
    # their person-mean predictors too
    logCols = LOG_VARS + ["meanLag" + v[0].upper() + v[1:] for v in LOG_VARS]
    miceData = cohort.drop(columns="id")  # id is a label, not a predictor
    assert (miceData[logCols].min() > 0).all()  # log needs positive values
    miceData[logCols] = np.log(miceData[logCols])  # impute skewed variables on the log scale
    imputedCohort = mice.MICEData(miceData)

    def rhs(var, drop):
        """Formula with all other columns except var and the dummies in drop."""
        return " + ".join(c for c in miceData.columns if c != var and c not in drop)

    for var in miceData.columns[miceData.isna().any()]:
        sparse = [
            s
            for s in studyDummies.columns
            if miceData.loc[miceData[s] == 1, var].notna().sum() < 50
        ]
        if sparse:
            imputedCohort.set_imputer(var, formula=rhs(var, sparse))
            if verbose:
                print(f"{var}: no study shift for {sparse}")
    np.random.seed(SEED)
    imputedCohort.update_all(20)
    imputedCohort.data[logCols] = np.exp(imputedCohort.data[logCols])  # back to original units
    # said treated, but imputed count below 1: treated -> at least one drug
    lowTreated = treatedBP & (imputedCohort.data.antiHypertensiveCount.to_numpy() < 1)
    if verbose:
        print(
            "treated people with imputed BP medication count raised to 1:", int(lowTreated.sum())
        )
    imputedCohort.data.loc[lowTreated, "antiHypertensiveCount"] = 1
    return {
        "imputedCohort": imputedCohort,
        "cohort": cohort,
        "miceData": miceData,
        "studyMap": studyMap,
        "studyDummies": studyDummies,
        "raceCodes": raceCodes,
    }
