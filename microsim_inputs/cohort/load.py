"""Reads the two cohort files and attaches the drugs recorded at each visit."""

import os

import numpy as np
import pandas as pd

COHORT_FILE = "combinedCohort.dta"  # one row per person and visit, six cohort studies
MEDS_FILE = "meds.dta"  # the drug classes recorded at each visit


def read_files(dataDir):
    """Returns (completeCohort, medsCohort) as read. The files are private, never in the repo."""
    files = (COHORT_FILE, MEDS_FILE)
    missing = [f for f in files if not os.path.exists(os.path.join(dataDir, f))]
    if missing:
        raise FileNotFoundError(
            f"{', '.join(missing)} not found in {dataDir}. The cohort files are not public: "
            "pass the folder that holds them with --data."
        )
    medsCohort = pd.read_stata(os.path.join(dataDir, MEDS_FILE)).copy()
    # the afib-related columns are not BP drugs, probably they were included by accident
    bpCols = [
        "medsbpace",
        "medsbparb",
        "medsbpalphabs",
        "medsbpbetabs",
        "medsbpcalbs",
        "medsbpdiur",
        "medsbprenin",
        "medsbpvas",
        "medsbpoth",
    ]
    afibCols = ["afibslfrep", "Hxafib", "afibinc"]
    medsCohort = medsCohort.assign(
        # leave nulls as nulls to be imputed later
        antiHypertensiveCount=medsCohort[bpCols].sum(axis=1, min_count=1),
        statin=medsCohort["medsstatinshchol"],
        afib=(medsCohort[afibCols] == 1).any(axis=1).astype(int),
        # days since first visit and visit number are needed for the join
    )[
        [
            "newid",
            "antiHypertensiveCount",
            "statin",
            "visitcounter",
            "afib",
            "daysfromvisit1",
            "visitno",
        ]
    ]
    completeCohort = pd.read_stata(os.path.join(dataDir, COHORT_FILE))
    return completeCohort, medsCohort


def join_medication(completeCohort, medsCohort):
    """Attaches the drugs recorded at the same visit. No value is changed."""
    # remove the b'' from the ids for the merge with the medication file
    completeCohort["newid"] = completeCohort["newid"].str[2:-1]
    completeCohort.drop(
        labels=["afibinc", "hxafib", "afibslfrep", "ttoafib", "afibdt", "afib"],
        axis="columns",
        inplace=True,
    )
    # same visit in both files = same person, day and visit number (visitcounter numbers ARIC
    # rows differently in the two files)
    medsKey = ["newid", "daysfromvisit1", "visitno"]
    # 70 keys appear twice, with identical drug values
    medsJoin = medsCohort.drop(columns="visitcounter").drop_duplicates(medsKey)
    nBefore = len(completeCohort)
    completeCohort = completeCohort.merge(medsJoin, how="left", on=medsKey)
    assert len(completeCohort) == nBefore  # the join must not add rows
    return completeCohort


def clean_medication(completeCohort):
    """The files record medication in two places that disagree: the drug classes recorded at
    the visit (the number of BP drug classes, statin yes/no) and the person's yes/no answers
    ("on BP medication?", "on a cholesterol drug?"). Many visits have no drug classes at all,
    58% in CARDIA, although the person answered the question, and some people have no BP drug
    class recorded but say they are treated.
    The two are made to agree: says not treated and no class recorded -> 0 BP drugs; says
    treated but 0 classes recorded -> the number is unknown (imputed, then raised to at least
    1); CARDIA's statin, incompletely recorded, is the cholesterol drug answer; says no
    cholesterol drug -> no statin, in every study."""
    # untreated -> 0
    completeCohort.loc[
        completeCohort.antiHypertensiveCount.isna() & (completeCohort.htntx == 0),
        "antiHypertensiveCount",
    ] = 0
    # says treated but no drug class recorded -> count unknown (imputed, then raised to at least
    # 1 after the imputation)
    completeCohort.loc[
        (completeCohort.htntx == 1) & (completeCohort.antiHypertensiveCount == 0),
        "antiHypertensiveCount",
    ] = np.nan
    isCardia = completeCohort.studyname == "b'cardia'"  # CARDIA drug classes are incomplete
    # CARDIA rows without a recorded statin that have the yes/no cholesterol drug answer
    useYesNo = isCardia & completeCohort.choltx.notna() & (completeCohort.statin != 1)
    completeCohort.loc[useYesNo, "statin"] = completeCohort.loc[useYesNo, "choltx"]
    # no cholesterol drug -> no statin (all studies)
    completeCohort.loc[completeCohort.statin.isna() & (completeCohort.choltx == 0), "statin"] = 0
    return completeCohort
