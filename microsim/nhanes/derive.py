"""Builds the variables microsim uses from the raw NHANES columns (notebook cell 8, second half,
and cells 9 and 19)."""

import numpy as np
import pandas as pd

from microsim.risk_factors.alcohol_category import AlcoholCategory
from microsim.risk_factors.education import Education


def correct_creatinine_1999(combined):
    # CDC correction for the 1999-2000 serum creatinine: that cycle's lab method read low, CDC
    # re-measured stored samples and gives
    # standard creatinine = 1.013 x reported value + 0.147 for 1999-2000 only (no correction
    # needed for 2001-2004). Source: CDC 'General note for serum creatinine',
    # https://www.cdc.gov/nchs/data/nhanes/nhanes_03_04/general_%20note_for_serum_creatinine.pdf
    # Without it the 1999 adult mean is 0.76 mg/dL against 0.87-0.93 in every later cycle.
    # (plain arrays: the index of combined has duplicate labels)
    creat1999 = (combined["year"].astype(str) == "1999").to_numpy()
    creatReported = combined.serumCreatinine.to_numpy(dtype=float)  # values as reported by CDC
    combined["serumCreatinine"] = np.where(creat1999, 1.013 * creatReported + 0.147, creatReported)
    # check: mean creatinine per cycle before and after, only 1999 should change (about +0.16)
    print(
        pd.DataFrame(
            {"reported": creatReported, "used": combined.serumCreatinine.to_numpy(dtype=float)}
        )
        .groupby(combined["year"].to_numpy())
        .mean()
        .round(3)
    )
    return combined


def add_physical_activity(combined):
    combined["anyPhysicalActivity"] = 0
    combined.loc[
        (combined.vigorousWork == 1)
        | (combined.moderateWork == 1)
        | (combined.walkBicyle == 1)
        | (combined.vigorousRecreation == 1)
        | (combined.moderateRecreation == 1),
        "anyPhysicalActivity",
    ] = 1
    combined.loc[
        (combined.walkBikeOld == 1) | (combined.vigorousOld == 1) | (combined.moderateOld == 1),
        "anyPhysicalActivity",
    ] = 1
    combined.drop(
        labels=[
            "vigorousWork",
            "moderateWork",
            "walkBicyle",
            "vigorousRecreation",
            "moderateRecreation",
            "walkBikeOld",
            "vigorousOld",
            "moderateOld",
        ],
        axis=1,
        inplace=True,
    )
    return combined


# combine the two smoking status variables into a variable that fits into ASCVD
def generateSmokingStatus(x):
    if np.isclose(x.currentSmoker, 1, 0.0001) or np.isclose(x.currentSmoker, 2, 0.0001):
        return "2"
    elif np.isclose(x.quantitySmoked, 1, 0.0001):
        return "1"
    else:
        return "0"


def add_smoking_race_education(combined):
    combined["education"] = combined["education"].replace(to_replace=[7, 9], value=np.nan)
    smokingStatusValues = [generateSmokingStatus(x) for _, x in combined.iterrows()]
    combined = combined.assign(
        smokingStatus=pd.Series(data=smokingStatusValues, index=combined.index, dtype="category")
    )
    combined.drop(labels=["currentSmoker", "quantitySmoked"], axis=1, inplace=True)
    combined.raceEthnicity = combined.raceEthnicity.astype("int")
    combined.raceEthnicity = combined.raceEthnicity.astype("category")
    # small amount of mnissing data...will crudely impute with temost common value
    combined["education"] = combined["education"].fillna(4)
    combined[["education"]] = combined[["education"]].astype("int")
    combined.education = combined.education.astype("category")
    return combined


def add_mean_blood_pressure(combined):
    combined["meanSBP"] = combined[["sbp1", "sbp2", "sbp3", "sbp4"]].mean(axis=1)
    combined["meanDBP"] = combined[["dbp1", "dbp2", "dbp3", "dbp4"]].mean(axis=1)
    return combined


def add_alcohol_per_week(combined):
    # drinks per week = drinks on a drinking day x drinking days per week (NHANES ALQ codebooks
    # 1999-2000 to 2017-2018)
    # plain numpy arrays are used below because the index of combined has duplicate labels (it
    # restarts in every cycle) and pandas cannot line up columns by such an index
    alcYear = pd.to_numeric(combined["year"], errors="coerce").to_numpy(dtype=float)
    # rounding because read_sas can return 5.4e-79 for 0
    alcFreqQ = np.round(combined.alcoholFreqQ.to_numpy(dtype=float))
    # 1 = per week, 2 = per month, 3 = per year
    alcFreqU = np.round(combined.alcoholFreqU.to_numpy(dtype=float))
    # weeks in the unit of the answer
    alcUnitsPerWeek = np.select(
        [alcFreqU == 1, alcFreqU == 2, alcFreqU == 3], [1.0, 4.345, 52.14], default=np.nan
    )
    alcDaysPerWeek = alcFreqQ / alcUnitsPerWeek
    # impossible answers and the refused/don't know codes (777, 999) become missing
    alcFreqValid = (
        ((alcFreqU == 1) & (alcFreqQ <= 7))
        | ((alcFreqU == 2) & (alcFreqQ <= 31))
        | ((alcFreqU == 3) & (alcFreqQ <= 366))
    )
    alcDaysPerWeek = np.where(alcFreqValid, alcDaysPerWeek, np.nan)
    # 0 = never in the past 12 months, whatever the unit
    alcDaysPerWeek = np.where(alcFreqQ == 0, 0.0, alcDaysPerWeek)
    # 2017-18 asks how often as categories (ALQ121), midpoints are used: 1 every day, 2 nearly
    # every day, 3 three to four times a week, 4 two times a week, 5 once a week, 6 two to three
    # times a month, 7 once a month, 8 seven to eleven times a year, 9 three to six times a year,
    # 10 one to two times a year, 0 never in the last year (77, 99 refused/don't know become
    # missing)
    alcFreqCat = np.round(combined.alcoholFreqCat.to_numpy(dtype=float))
    alcDaysPerWeekFromCategory = (
        pd.Series(alcFreqCat)
        .map(
            {
                0: 0.0,
                1: 7.0,
                2: 5.5,
                3: 3.5,
                4: 2.0,
                5: 1.0,
                6: 2.5 / 4.345,
                7: 1 / 4.345,
                8: 9 / 52.14,
                9: 4.5 / 52.14,
                10: 1.5 / 52.14,
            }
        )
        .to_numpy(dtype=float)
    )
    alcDaysPerWeek = np.where(np.isnan(alcDaysPerWeek), alcDaysPerWeekFromCategory, alcDaysPerWeek)
    # ALQ130, drinks on the days they drink
    alcDrinks = np.round(combined.alcoholDrinksPerDay.to_numpy(dtype=float))
    # 77, 99 = refused/don't know up to 2003-04 (largest real value in those years is 50)
    alcDrinks = np.where((alcYear < 2005) & (alcDrinks >= 77), np.nan, alcDrinks)
    # 777, 999 = refused/don't know from 2005-06 (95 is the largest value that can be entered)
    alcDrinks = np.where(alcDrinks <= 95, alcDrinks, np.nan)
    combined["alcoholPerWeek"] = alcDrinks * alcDaysPerWeek
    # did not drink in the past 12 months
    combined.alcoholPerWeek = np.where(alcDaysPerWeek == 0, 0, combined.alcoholPerWeek)
    # fewer than 12 drinks in their lifetime (1999-2016)
    combined.alcoholPerWeek = np.where(
        np.round(combined.alcoholLifetime.to_numpy(dtype=float)) == 2, 0, combined.alcoholPerWeek
    )
    # never had a drink (2017-18)
    combined.alcoholPerWeek = np.where(
        np.round(combined.alcoholEver.to_numpy(dtype=float)) == 2, 0, combined.alcoholPerWeek
    )
    # check by cycle, ages 20+: share with 0 should be roughly stable (not falling over the
    # cycles), mean in low single digits, 14 or more a small minority
    alcCheck = pd.DataFrame(
        {
            "year": alcYear,
            "age": combined.age.to_numpy(dtype=float),
            "alcoholPerWeek": combined.alcoholPerWeek.to_numpy(dtype=float),
        }
    )
    print(
        alcCheck.loc[alcCheck.age >= 20]
        .groupby("year")
        .alcoholPerWeek.agg(
            n="size",
            missing=lambda x: x.isna().sum(),
            shareZero=lambda x: (x == 0).mean(),
            mean="mean",
            median="median",
            share14plus=lambda x: (x >= 14).mean(),
        )
        .round(3)
    )
    return combined


def add_interview_and_bp_flags(combined):
    combined["completedInterview"] = 0
    combined.loc[combined.interviewStatus == 2, "completedInterview"] = 1

    # there are a bunch of very low DBPs that don't correlate with SBPs at all...we're going to
    # call those missing and then impute them
    combined.loc[combined.meanDBP < 40, "meanDBP"] = np.nan
    combined["year"] = pd.to_numeric(combined["year"], errors="coerce")
    combined["year"] = combined["year"].astype("Int64")
    combined["missingSBP"] = combined.meanSBP.isna()

    # get some information for anti-hypertensifes to help imputatino...
    combined.loc[combined["selfReportHtn"] != 1, "selfReportHtn"] = 0
    combined.loc[combined["selfReportCurrentHtnMed"] != 1, "selfReportCurrentHtnMed"] = 0
    return combined


# the less than 20 years old in the dataframe will have all of them the same category for
# education, smoking, alcohol and physical activity.
# This is done this way so that when others create population groups by categorical variables
# age group is one of those categorical variables, it goes 0-4, 5-9, 10-14, 15-19
# will be consistent with us here and that is extremely important when we sample from NHANES to
# create the population that fits the given categories (unless of course we do not use alcohol,
# edication, smoking, activity to do the sampling)
# but we do later in microsim have the people less than 20 years old obtain, during the
# simulation, a proper category for alcohol, education, alcohol and activity
def assign_kids_education(row):
    if row["age"] > 19:
        return row["education"]
    else:
        return Education.LESSTHANHIGHSCHOOL.value


def assign_kids_smoking(row):
    if row["age"] > 19:
        return row["smokingStatus"]
    else:
        return "0"  # SmokingStatus.NEVER.value


def assign_kids_alcohol(row):
    if row["age"] > 19:
        return row["alcoholPerWeek"]
    else:
        return AlcoholCategory.NONE.value


def assign_kids_activity(row):
    if row["age"] > 19:
        return row["anyPhysicalActivity"]
    else:
        return 1


def assign_kids_values(over18):
    over18["education"] = over18.apply(assign_kids_education, axis=1)
    over18["smokingStatus"] = over18.apply(assign_kids_smoking, axis=1)
    over18["alcoholPerWeek"] = over18.apply(assign_kids_alcohol, axis=1)
    over18["anyPhysicalActivity"] = over18.apply(assign_kids_activity, axis=1)
    return over18


def add_hypertension_flags(over18):
    over18["htn3"] = 0
    over18["htn4"] = 0

    over18["meanSBP3"] = over18[["sbp1", "sbp2", "sbp3"]].mean(axis=1)
    over18.loc[
        (
            (over18["meanSBP"] >= 140)
            | (over18["meanDBP"] >= 90)
            | (over18["antiHypertensive"] > 0)
        ),
        "htn4",
    ] = 1
    over18.loc[
        (
            (over18["meanSBP3"] >= 140)
            | (over18["meanDBP"] >= 90)
            | (over18["antiHypertensive"] > 0)
        ),
        "htn3",
    ] = 1
    return over18


def derive_variables(combined):
    """All the steps above in the notebook's order. Returns the dataframe the notebook calls
    over18 (a misleading name: it holds people of every age)."""
    combined = correct_creatinine_1999(combined)
    combined = add_physical_activity(combined)
    combined = add_smoking_race_education(combined)
    combined = add_mean_blood_pressure(combined)
    combined = add_alcohol_per_week(combined)
    combined = add_interview_and_bp_flags(combined)
    over18 = assign_kids_values(combined)
    over18 = add_hypertension_flags(over18)
    return over18
