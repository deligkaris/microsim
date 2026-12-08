"""Imputes the missing values with MICE (notebook cells 28 and 31)."""

import numpy as np
import pandas as pd
import statsmodels.imputation.mice as mice

SEED = 20261208  # the imputation draws random numbers: the same seed gives the same file


def prepare_regress_df(over18):
    regressDF = over18.copy()  # remember this includes everyone now
    regressDF = pd.get_dummies(regressDF, columns=["raceEthnicity", "smokingStatus", "education"])
    regressDF.drop(
        labels=["SEQN", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "interviewStatus"], axis=1, inplace=True
    )
    regressDF.drop(
        labels=["sbp1", "sbp2", "sbp3", "sbp4", "dbp1", "dbp2", "dbp3", "dbp4"],
        axis=1,
        inplace=True,
    )
    regressDF.drop(
        labels=["alcoholDrinksPerDay", "alcoholLastYear", "alcoholLifetime"], axis=1, inplace=True
    )
    # helper columns for alcoholPerWeek, not for the imputation
    regressDF.drop(
        labels=["alcoholFreqQ", "alcoholFreqU", "alcoholFreqCat", "alcoholEver"],
        axis=1,
        inplace=True,
    )

    regressDF.year = regressDF.year.astype("Int64")
    regressDF.completedInterview = regressDF.completedInterview.astype("Int64")
    regressDF.missingSBP = regressDF.missingSBP.astype("Int64")
    regressDF.selfReportStroke = regressDF.selfReportStroke == 1
    regressDF.selfReportMI = regressDF.selfReportMI == 1
    regressDF.selfReportMI = regressDF.selfReportMI.astype("Int64")
    regressDF.selfReportStroke = regressDF.selfReportStroke.astype("Int64")
    regressDF.selfReportHtn = regressDF.selfReportHtn.astype("Int64")
    regressDF.selfReportCurrentHtnMed = regressDF.selfReportCurrentHtnMed.astype("Int64")
    regressDF["jnc8"] = 0
    regressDF.loc[((regressDF.meanSBP > 140) | (regressDF.meanDBP > 90)), "jnc8"] = 1
    regressDF.reset_index(inplace=True)
    return regressDF


def ols_formula(all_variables, dependent_var, vars_to_remove):
    copied_vars = all_variables.copy()
    copied_vars.remove(dependent_var)
    vars_for_formula = [var for var in copied_vars if var not in vars_to_remove]
    fml = ""
    first = True
    for col in vars_for_formula:
        if first:
            fml = fml + col
        else:
            fml = fml + " + " + col
        first = False
    return fml


def impute(regressDF, seed=SEED):
    """Returns (imputedData, int64_cols): the MICE data after 20 cycles, and the columns of
    regressDF that were integers before the imputation."""
    cols = [
        "a1c",
        "age",
        "antiHypertensive",
        "bmi",
        "gender",
        "hdl",
        "ldl",
        "otherLipidLowering",
        "selfReportMI",
        "selfReportStroke",
        "statin",
        "timeInUS",
        "tot_chol",
        "trig",
        "waist",
        "weight",
        "year",
        "anyPhysicalActivity",
        "meanSBP",
        "meanDBP",
        "alcoholPerWeek",
        "raceEthnicity_1",
        "raceEthnicity_2",
        "raceEthnicity_3",
        "raceEthnicity_4",
        "raceEthnicity_5",
        "smokingStatus_0",
        "smokingStatus_1",
        "smokingStatus_2",
        "education_1",
        "education_2",
        "education_3",
        "education_4",
        "education_5",
        "serumCreatinine",
        "urineAlbumin",
    ]

    # statsmodels do not recognize Int64 I used above...so convert those to float for now...
    int64_cols = regressDF.select_dtypes(include=["Int64", "Int32"]).columns
    regressDF[int64_cols] = regressDF[int64_cols].astype(float)

    # by trial and error I found that mice needs these columns...
    colsNeeded = cols + ["jnc8", "selfReportHtn", "selfReportCurrentHtnMed", "WTINT2YR"]

    np.random.seed(seed)
    imputedData = mice.MICEData(regressDF[colsNeeded])

    # have to leave LDL and trig out of each other's imputations...since their missingness is
    # highly correlated
    formulas = {}

    ldlFormula = ols_formula(cols, "ldl", ["trig"])
    formulas["ldl"] = ldlFormula
    imputedData.set_imputer("ldl", formula=ldlFormula)

    trigFormula = ols_formula(cols, "trig", ["ldl"])
    formulas["trig"] = trigFormula
    imputedData.set_imputer("trig", formula=trigFormula)

    # antihypetensive is a poisson...
    antiHypertensiveFormula = ols_formula(
        cols, "antiHypertensive", ["smokingStatus_0", "smokingStatus_1", "smokingStatus_2"]
    )
    antiHypertensiveFormula += (
        "+ selfReportHtn + selfReportCurrentHtnMed + jnc8 +  meanSBP*jnc8 + meanDBP*jnc8 "
        "+ meanSBP*selfReportCurrentHtnMed "
    )
    formulas["antiHypertensive"] = antiHypertensiveFormula
    imputedData.set_imputer("antiHypertensive", formula=antiHypertensiveFormula)

    for var in [
        "a1c",
        "hdl",
        "tot_chol",
        "weight",
        "bmi",
        "meanSBP",
        "meanDBP",
        "waist",
        "anyPhysicalActivity",
        "alcoholPerWeek",
        "statin",
        "otherLipidLowering",
        "serumCreatinine",
        "urineAlbumin",
    ]:
        formula = ols_formula(cols, var, [])
        imputedData.set_imputer(var, formula=formula)
        formulas[var] = formula

    imputedData.update_all(20)
    return imputedData, int64_cols
