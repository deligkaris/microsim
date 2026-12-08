"""Loads the downloaded files of every cycle into one dataframe (notebook cell 8, first half)."""

import os

import numpy as np
import pandas as pd

from microsim.nhanes.download import RAW_DIR

# labs whose missing file would otherwise only show up as a column of imputed values
_LABS = ["tot_chol", "hdl", "trig", "ldl", "a1c", "serumCreatinine"]


# loads the files from a year — starts with the demographics files and then merges in all of the
# other subfiles in the directory
def loadYear(dir):
    demographics = getDemographics(dir)
    otherFiles = next(os.walk(dir))[2]
    otherFiles.remove(demographics)

    demoSAS = pd.read_sas(dir + os.sep + demographics)
    for other in otherFiles:
        if other[-3:] == "csv":
            otherSAS = pd.read_csv(dir + os.sep + other)
            demoSAS = demoSAS.merge(otherSAS, how="left", on=["SEQN"])
        elif other.startswith("RXQ"):
            continue
        elif other[-3:].lower() == "xpt":
            otherSAS = pd.read_sas(dir + os.sep + other)
            demoSAS = demoSAS.merge(otherSAS, how="left", on=["SEQN"])
    folder_name = os.path.basename(dir)  # result: "2011-2012"
    year = folder_name.split("-")[0]  # result: "2011"
    demoSAS["year"] = year

    columnNameMappings = {
        "RIDAGEYR": "age",
        "RIAGENDR": "gender",
        "RIDRETH1": "raceEthnicity",
        "BPXSY1": "sbp1",
        "BPXSY2": "sbp2",
        "BPXSY3": "sbp3",
        "BPXSY4": "sbp4",
        "BPXDI1": "dbp1",
        "BPXDI2": "dbp2",
        "BPXDI3": "dbp3",
        "BPXDI4": "dbp4",
        "LBXGH": "a1c",
        "LBDHDD": "hdl",
        "LBXTC": "tot_chol",
        "SMQ040": "currentSmoker",
        "SMQ020": "quantitySmoked",
        "BMXWT": "weight",
        "BMXBMI": "bmi",
        "BMXWAIST": "waist",
        "LBDLDL": "ldl",
        "LBXTR": "trig",
        "DMDYRSUS": "timeInUS",
        "MCQ160E": "selfReportMI",
        "MCQ180E": "selfReportMIAge",
        "MCQ160F": "selfReportStroke",
        "MCQ180F": "selfReportStrokeAge",
        "DMDEDUC2": "education",
        "antiHypertensive": "antiHypertensive",
        "statin": "statin",
        "otherLipidLowering": "otherLipidLowering",
        "PAQ605": "vigorousWork",
        "PAQ620": "moderateWork",
        "PAQ635": "walkBicyle",
        "PAQ650": "vigorousRecreation",
        "PAQ665": "moderateRecreation",
        "PAD020": "walkBikeOld",
        "PAD200": "vigorousOld",
        "PAD320": "moderateOld",
        "ALQ130": "alcoholDrinksPerDay",
        "ALQ100": "alcoholLastYear",
        "ALQ110": "alcoholLifetime",
        "RIDSTATR": "interviewStatus",
        "BPQ020": "selfReportHtn",
        "BPQ050A": "selfReportCurrentHtnMed",
        "URXUMA": "urineAlbumin",
        "LBXSCR": "serumCreatinine",
    }

    alternateNames = {
        "LBXTC": ["LBXTC_x"],
        "LBDHDD": ["LBDHDL", "LBXHDD", "LBDHDL_x"],
        "LBXSCR": ["LBDSCR"],
    }
    # alcohol needs how often people drink, not only how much on a drinking day (ALQ130):
    # ALQ120Q/U = how often in past 12 months and its unit (1999-2016), ALQ121 = same as
    # categories (2017-18), ALQ111 = ever had a drink (2017-18)
    columnNameMappings.update(
        {
            "ALQ120Q": "alcoholFreqQ",
            "ALQ120U": "alcoholFreqU",
            "ALQ121": "alcoholFreqCat",
            "ALQ111": "alcoholEver",
        }
    )
    # 'at least 12 drinks in any one year' is ALQ100 only in 1999-2000, ALD100 in 2001-2002,
    # ALQ101 in 2003-2016
    alternateNames["ALQ100"] = ["ALD100", "ALQ101"]

    # we have a couple variable names that get remapped to differnet names...this will remap them
    # all to consistent names
    for key in alternateNames.keys():
        if key not in demoSAS:
            print(str(key) + " is missing from year: " + str(year))
            for value in alternateNames[key]:
                if value in demoSAS:
                    print("rename: " + value + " to key: " + key)
                    demoSAS.rename(columns={value: key}, inplace=True)

    columnsToKeep = list(columnNameMappings.keys())
    columnsToKeep.extend(["SEQN", "WTINT2YR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "year"])

    # some of the factors that we car eabout are missing in given years...add them and make them
    # null here.
    for value in columnsToKeep:
        if value not in demoSAS:
            demoSAS[value] = np.nan

    demoSAS = demoSAS[columnsToKeep]
    demoSAS.rename(columns=columnNameMappings, inplace=True)

    return demoSAS


def getDemographics(dir):
    files = next(os.walk(dir))[2]
    for file in files:
        if file.startswith("DEMO"):
            return file
    raise Exception("Unable to find demographics file in directory: " + dir)


# the med files are going to be our exception — for all of the other files, we just need to get a
# single row per person
# for meds, there are multiple rows per person...so, we'll build a summary file that extracts the
# med fieds that we care about into a summary file with one line per person
def convertMedsToMedSummaryFiles(dir, drugDatafile):
    allFiles = next(os.walk(dir))[2]
    for file in allFiles:
        if file.startswith("RXQ_RX"):
            medsFile = pd.read_sas(os.path.join(dir, file))
            summary = (
                medsFile.merge(drugDatafile, on="RXDDRGID")
                .groupby("SEQN")[["SEQN", "antiHypertensive", "statin", "otherLipidLowering"]]
                .sum()
            )
            # people who answered "no prescription drugs" take none (RXD030 in 1999, 2001)
            useColumn = "RXDUSE" if "RXDUSE" in medsFile else "RXD030"
            noDrugs = medsFile.loc[medsFile[useColumn] == 2, "SEQN"].unique()
            summary = summary.reindex(summary.index.union(noDrugs), fill_value=0)
            summary.to_csv(os.path.join(dir, "medSummary.csv"))


def load_all_years(drugDatafile):
    """Iterates through the raw folder, which has one subfolder (named by its years) for each
    cycle, and returns all cycles 1999-2017 in one dataframe."""
    root = next(os.walk(RAW_DIR))[0]
    yearDirs = next(os.walk(RAW_DIR))[1]
    # keep only the survey cycles 1999-2017 (the 1988-1989 folder holds the drug table)
    yearDirs = sorted(d for d in yearDirs if d[:4].isdigit() and 1999 <= int(d[:4]) <= 2017)
    yearDirsWithRoot = [root + os.sep + year for year in yearDirs]

    [convertMedsToMedSummaryFiles(x, drugDatafile) for x in yearDirsWithRoot]
    yearDataFrames = [loadYear(x) for x in yearDirsWithRoot]
    combined = pd.concat(yearDataFrames, sort=True)
    # people with a measured value per survey year; a 0 means that year's lab file was not loaded
    measured = combined.groupby("year")[_LABS].count()
    print(measured)
    if (measured == 0).any().any():
        raise RuntimeError("A lab has no measured value in some survey year, see the table above.")
    return combined
