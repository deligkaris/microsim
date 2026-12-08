"""Rebuilds the NHANES dataframe from the CDC files (the steps of the notebook, in its order;
the export is notebook cell 51). Run with: poetry run build-nhanes"""

import argparse
import datetime
import os
import shutil

from microsim.common.data_loader import get_absolute_datafile_path
from microsim.nhanes.derive import derive_variables
from microsim.nhanes.download import download_all, get_drug_datafile
from microsim.nhanes.impute import impute, prepare_regress_df
from microsim.nhanes.load import load_all_years

# the rebuilt file (ignored by git); microsim reads data/fullyImputedDataset.dta
BUILT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "built")
FILE_NAME = "fullyImputedDataset.dta"
# used by the imputation, never read by microsim
COLUMNS_NOT_EXPORTED = [
    "weight",
    "urineAlbumin",
    "otherLipidLowering",
    "jnc8",
    "selfReportHtn",
    "selfReportCurrentHtnMed",
    "selfReportMI",
    "selfReportStroke",
]


def export(imputedData, regressDF, over18, int64_cols, path):
    # the imputation reset the time in US variable...we actally want the nulls there because they
    # represent people that have been in the US their whole lives
    imputedDataset = imputedData.data
    imputedDataset.timeInUS = regressDF.timeInUS.values
    imputedDataset["raceEthnicity"] = over18.raceEthnicity.values
    imputedDataset["smokingStatus"] = over18.smokingStatus.values
    imputedDataset["education"] = over18.education.values
    imputedDataset["selfReportStrokeAge"] = over18.selfReportStrokeAge.values
    imputedDataset["selfReportMIAge"] = over18.selfReportMIAge.values
    imputedDataset.raceEthnicity.astype("int")
    imputedDataset.drop(
        labels=["smokingStatus_0", "smokingStatus_1", "smokingStatus_2"], axis=1, inplace=True
    )
    imputedDataset.drop(
        labels=[
            "raceEthnicity_1",
            "raceEthnicity_2",
            "raceEthnicity_3",
            "raceEthnicity_4",
            "raceEthnicity_5",
        ],
        axis=1,
        inplace=True,
    )
    imputedDataset.drop(
        labels=["education_1", "education_2", "education_3", "education_4", "education_5"],
        axis=1,
        inplace=True,
    )

    int64_cols = int64_cols.difference(
        ["index", "ucod", "completedInterview", "missingSBP", "htn3", "htn4"]
    )
    imputedDataset[int64_cols] = imputedDataset[int64_cols].astype("Int64")

    cols_to_fix = ["raceEthnicity", "education"]
    for col in cols_to_fix:
        # This turns the labels into strings so Stata doesn't complain
        imputedDataset[col] = imputedDataset[col].astype(str)
    cols_to_fix = [
        "selfReportMI",
        "selfReportStroke",
        "year",
        "anyPhysicalActivity",
        "jnc8",
        "selfReportHtn",
        "selfReportCurrentHtnMed",
        "age",
    ]
    for col in cols_to_fix:
        # This turns the labels into ints in order to be consistent with how the NHANES dataframe
        # was originally created by JB
        imputedDataset[col] = imputedDataset[col].astype(int)

    imputedDataset = imputedDataset.drop(labels=COLUMNS_NOT_EXPORTED, axis=1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # the Stata format stores the time of writing: fixed, so the same build gives the same file
    imputedDataset.to_stata(path, time_stamp=datetime.datetime(2026, 1, 1))
    return imputedDataset


def build(path=None):
    """Downloads what is missing, rebuilds the dataframe and writes it to path (default: the
    built folder). Returns the dataframe."""
    if path is None:
        path = os.path.join(BUILT_DIR, FILE_NAME)
    download_all()
    drugDatafile = get_drug_datafile()
    combined = load_all_years(drugDatafile)
    over18 = derive_variables(combined)
    regressDF = prepare_regress_df(over18)
    imputedData, int64_cols = impute(regressDF)
    imputedDataset = export(imputedData, regressDF, over18, int64_cols, path)
    print(imputedDataset.groupby("year").size())
    print("wrote " + path)
    return imputedDataset


def main():
    parser = argparse.ArgumentParser(description="Rebuild the NHANES dataframe from CDC files.")
    parser.add_argument(
        "--install",
        action="store_true",
        help="also replace microsim/data/" + FILE_NAME + " with the rebuilt file",
    )
    args = parser.parse_args()
    build()
    if args.install:
        installed = get_absolute_datafile_path(FILE_NAME)
        shutil.copyfile(os.path.join(BUILT_DIR, FILE_NAME), installed)
        print("installed " + installed)


if __name__ == "__main__":
    main()
