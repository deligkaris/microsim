"""The corrections applied to the cohort data before the imputation, one function per issue.
Each takes the visit table (completeCohort) and returns it."""

import numpy as np
import pandas as pd

# --- blood pressure instrument ---
# Older instruments (random-zero sphygmomanometers) required a zero value to be measured and
# subtracted from every reading. In this data that affects ARIC, CARDIA, CHS and FOS, each in a
# different way. Subtracting a mean zero corrects the mean, not the individual measurements.

RZ_OFFSET = 20.0


def correct_random_zero_aric_cardia(completeCohort):
    """ARIC (first 20 years) and CARDIA (first 18 years): all BP readings are about 20 mmHg too
    high, as if the zero values were never subtracted. Evidence: the CARDIA random-zero variables
    average about 21 mmHg (dbGaP phs000285), and a CARDIA publication reports a mean SBP of 111
    for the first years (PMC8285563) against 131 here."""
    yrs = completeCohort.daysfromvisit1 / 365
    rz = ((completeCohort.studyname == "b'cardia'") & (yrs < 18)) | (
        (completeCohort.studyname == "b'aric'") & (yrs < 20)
    )
    bpCols = ["sbp", "dbp", "sbp1", "sbp2", "sbp3", "dbp1", "dbp2", "dbp3", "sbpavg", "dbpavg"]
    for col in bpCols:
        completeCohort.loc[rz, col] = completeCohort[col].where(
            ~rz, completeCohort[col] - RZ_OFFSET
        )[rz]
    return completeCohort


def correct_chs_first_sbp(completeCohort):
    """CHS years 0 and 1: SBP readings 1 and 2 are inflated (random-zero instrument) while
    sbpavg is the average of the corrected readings (CHS has corrected variables SYSC114,
    SYSC214; dbGaP phs000287). The visit's average zero, readings minus sbpavg, is subtracted.
    The DBP readings are already corrected."""
    for c in ["sbpavg", "sbp1", "sbp2"]:
        completeCohort[c] = completeCohort[c].astype(float)
    # CHS years 0-1
    chsRz = (completeCohort.studyname == "b'chs'") & (completeCohort.daysfromvisit1 / 365.25 < 1.5)
    # visit's average random zero
    zero = completeCohort[["sbp1", "sbp2"]].mean(axis=1) - completeCohort.sbpavg
    completeCohort.loc[chsRz, ["sbp1", "sbp2"]] = completeCohort.loc[chsRz, ["sbp1", "sbp2"]].sub(
        zero[chsRz], axis=0
    )
    return completeCohort


def fill_fos_exam9_sbp(completeCohort):
    """FOS exam 9 has DBP readings but no SBP readings (the readings came from two files with
    different column names). The visit average, always present, stands in for both readings."""
    fos9 = (completeCohort.studyname == "b'fos'") & (completeCohort.visitno == 9)
    for col in ["sbp1", "sbp2"]:
        completeCohort.loc[fos9, col] = completeCohort.loc[fos9, "sbp"]
    return completeCohort


def recompute_bp_averages(completeCohort):
    """With the mean of the bias removed, the visit averages are obtained from the readings."""
    completeCohort.drop(labels=["sbpavg", "dbpavg"], axis="columns", inplace=True)
    completeCohort = completeCohort.copy()
    for col in ["dbp1", "dbp2", "dbp3"]:
        # limit from the outliers check
        completeCohort.loc[completeCohort[col] < 30, col] = np.nan
    completeCohort["sbpavg"] = completeCohort[["sbp1", "sbp2", "sbp3"]].mean(axis=1)
    completeCohort["dbpavg"] = completeCohort[["dbp1", "dbp2", "dbp3"]].mean(axis=1)
    return completeCohort


# --- gender map in FOS ---


def reverse_fos_gender(completeCohort):
    """The FOS data dictionary has 1 = male, 2 = female, which seems not to have been applied:
    this data has 2579 FOS men and 2424 women, against 2483 men and 2641 women enrolled
    (framinghamheartstudy.org), and the women - men differences in the labs have the opposite
    sign from the other studies. The FOS coding is reversed."""
    fos = completeCohort.studyname == "b'fos'"
    for col in ["female0", "female"]:
        completeCohort.loc[fos, col] = 1 - completeCohort.loc[fos, col]
    return completeCohort


# --- creatinine ---


def correct_aric_creatinine(completeCohort):
    """ARIC creatinine was measured with the Cleveland Clinic method, which overestimates it.
    Published recalibration to IDMS (PMC4782184, Clin Chem 61(7):938): visits 1 and 2 -0.24,
    visit 4 +0.18, then x 0.95; visit 5 is already IDMS."""
    aric = completeCohort.studyname == "b'aric'"
    shift = completeCohort.visitno.map({1: -0.24, 2: -0.24, 4: 0.18})
    rows = aric & shift.notna()
    completeCohort["creatin"] = completeCohort.creatin.astype("float64")
    # impossible raw values; imputed later; limit from the outliers check
    completeCohort.loc[completeCohort.creatin < 0.35, "creatin"] = np.nan
    completeCohort.loc[rows, "creatin"] = (
        completeCohort.loc[rows, "creatin"] + shift[rows]
    ) * 0.95
    return completeCohort


def estimate_fos_creatinine_shifts(completeCohort):
    """FOS has a similar issue but no published shifts. The offset of each exam is estimated as
    FOS minus CARDIA/MESA (white, same 5-year age band and sex), averaged over bands weighted by
    FOS counts. Exams 8 and 9 should come out near 0 (already IDMS-like).

    Returns (offsets by exam, the shifts to apply to exams 2, 5 and 7)."""
    cr = completeCohort[completeCohort.creatin.notna() & (completeCohort.racebpcog == 2)].copy()
    cr["band"] = ((cr.age0 + cr.daysfromvisit1 / 365) // 5) * 5
    ref = (
        cr[cr.studyname.isin(["b'cardia'", "b'mesa'"])]
        .groupby(["band", "female0"])
        .creatin.agg(refMean="mean", refN="count")
    )
    ref = ref[ref.refN >= 50]
    fosBands = (
        cr[cr.studyname == "b'fos'"]
        .groupby(["visitno", "band", "female0"])
        .creatin.agg(fosMean="mean", fosN="count")
        .join(ref, on=["band", "female0"], how="inner")
    )
    fosBands["diff"] = fosBands.fosMean - fosBands.refMean
    offsets = fosBands.groupby("visitno").apply(
        lambda g: pd.Series({"offset": np.average(g["diff"], weights=g.fosN), "n": g.fosN.sum()})
    )
    fosShift = (-offsets.loc[[2, 5, 7], "offset"]).round(2).to_dict()
    return offsets, fosShift


def apply_fos_creatinine_shifts(completeCohort, fosShift):
    """Adds the estimated shift of each exam, {exam: shift}, to the FOS creatinine values."""
    fos = completeCohort.studyname == "b'fos'"
    shift = completeCohort.visitno.map(fosShift)
    rows = fos & shift.notna()
    completeCohort.loc[rows, "creatin"] = completeCohort.loc[rows, "creatin"] + shift[rows]
    return completeCohort


def correct_chs_creatinine(completeCohort):
    """CHS needs a small adjustment at visits 2 and 5."""
    chs = completeCohort.studyname == "b'chs'"
    shift = completeCohort.visitno.map({2: -0.11, 5: -0.04})
    rows = chs & shift.notna()
    completeCohort.loc[rows, "creatin"] = (
        completeCohort.loc[rows, "creatin"] + shift[rows]
    ) * 0.95
    return completeCohort


# --- smoking ---


def smoking_blanks(completeCohort):
    """Blank smoking status rows by study."""
    return (
        completeCohort.smokestatus.isna().groupby(completeCohort.studyname.str.strip("b'")).sum()
    )


def fill_smoking_status(completeCohort, verbose=False):
    """Fills missing smoking status (0 never, 1 former, 2 current) from the person's 'smokes
    now' answers and their status at other visits: smokes now -> current; smoked before, not
    now -> former; says never at a later visit and never smoked -> never; the same status
    before and after a blank -> that status.

    The rule of each line is in its comment. verbose prints the blank rows left after each
    step, total and by study."""

    def blanks(step):
        """Blank smoking status so far, total and by study; printed when verbose."""
        n = s.isna().groupby(c.studyname.str.strip("b'")).sum()
        if verbose:
            print(f"{step:<22} {n.sum():>6,}  " + "  ".join(f"{k} {v:,}" for k, v in n.items()))

    # visits in time order per person
    c = completeCohort.sort_values(["newid", "daysfromvisit1"])
    s, g = c.smokestatus.copy(), c.newid  # status to rebuild, person id
    s[s.isna() & (c.smoke == 1)] = 2  # blank + smokes now -> current
    # smoked at this visit or earlier
    ever = (s.isin([1, 2]) | (c.smoke == 1)).astype(int).groupby(g).cummax() == 1
    s[ever & ((s == 0) | (s.isna() & (c.smoke == 0)))] = 1  # smoked before, not now -> former
    # says never at this or a later visit
    neverLater = (s == 0)[::-1].astype(int).groupby(g[::-1]).cummax()[::-1] == 1
    s[s.isna() & neverLater & ~ever] = 0  # blank, never later, never smoked -> never
    s[s.isna() & (s.groupby(g).ffill() == 0)] = 0  # last known status is never -> never
    blanks("step 1")
    # former before and after -> former
    s[s.isna() & (s.groupby(g).ffill() == 1) & (s.groupby(g).bfill() == 1)] = 1
    blanks("step 2")
    # current before and after -> current
    s[s.isna() & (s.groupby(g).ffill() == 2) & (s.groupby(g).bfill() == 2) & (c.smoke != 0)] = 2
    blanks("step 3")
    s[(s == 2) & (c.smoke == 0)] = 1  # filled as current but not smoking -> former
    completeCohort["smokestatus"] = s.reindex(completeCohort.index)  # original row order
    return completeCohort


def drop_rows_without_measurements(completeCohort, verbose=False):
    """Rows with no measured risk factor (many in NOMAS) carry no information for the models
    and are dropped, in all studies."""
    # not smokestatus: filled above
    measured = [
        "sbpavg",
        "dbpavg",
        "choltot",
        "cholhdl",
        "cholldl",
        "trig",
        "bmi",
        "waistcm",
        "glucosef",
        "hba1c",
        "creatin",
        "smoke",
        "alcperwk",
        "physact",
    ]
    keep = completeCohort[measured].notna().any(axis=1)
    if verbose:
        print(
            pd.DataFrame(
                {
                    "rows": completeCohort.groupby("studyname").size(),
                    "dropped": (~keep).groupby(completeCohort.studyname).sum(),
                }
            )
        )
    return completeCohort[keep].copy()


# --- limits, and the table that goes into the imputation ---


def apply_limits_and_ages(completeCohort, verbose=False):
    """Values outside plausible limits become missing; visits outside ages 18-110 are dropped."""
    # creatinine upper limit 6 (was 15): a handful of dialysis-range values inflated the yearly
    # noise
    limits = {
        "bmi": (12, 80),
        "cholhdl": (10, 200),
        "cholldl": (10, 1000),
        "glucosef": (40, 1000),
        "hba1c": (3.5, 20),
        "waistcm": (50, 200),
        "creatin": (0.35, 6),
    }
    for col, (lo, hi) in limits.items():
        bad = completeCohort[col].notna() & ~completeCohort[col].between(lo, hi)
        if verbose:
            print(f"{col}: {bad.sum()} set to NaN")
        completeCohort.loc[bad, col] = np.nan
    age = completeCohort.age0 + completeCohort.daysfromvisit1 / 365
    return completeCohort[age.between(18, 110)].copy()


def to_cohort_table(completeCohort):
    """The columns the models need, with microsim's names and codes. Keeps the row index of
    completeCohort."""
    cohort = completeCohort[
        [
            "newid",
            "visitcounter",
            "sbpavg",
            "dbpavg",
            "bmi",
            "trig",
            "smokestatus",
            "choltot",
            "cholhdl",
            "cholldl",
            "age0",
            "female0",
            "educ0",
            "daysfromvisit1",
            "racebpcog",
            "hba1c",
            "glucosef",
            "educ0",
            "physact",
            "waistcm",
            "antiHypertensiveCount",
            "statin",
            "afib",
            "alcperwk",
            "creatin",
            "studyname",
        ]
    ]
    cohort = cohort.assign(id=(cohort["newid"]).astype("category").cat.codes)
    cohort.drop(labels=["newid"], axis="columns", inplace=True)
    cohort.rename(
        columns={
            "sbpavg": "sbp",
            "dbpavg": "dbp",
            "smokestatus": "smokingStatus",
            "choltot": "totChol",
            "cholhdl": "hdl",
            "cholldl": "ldl",
            "age0": "baseAge",
            "female0": "gender",
            "educ0": "education",
            "hba1c": "a1c",
            "racebpcog": "raceEthnicity",
            "waistcm": "waist",
            "physact": "anyPhysicalActivity",
            "alcperwk": "alcoholPerWeek",
            "creatin": "creatinine",
        },
        inplace=True,
    )
    cohort = cohort.loc[:, ~cohort.columns.duplicated()]
    cohort["gender"] = cohort["gender"].replace({0: 1, 1: 2})
    cohort.raceEthnicity = cohort.raceEthnicity.replace({1: 4, 2: 3, 3: 2, 9: 5})
    return cohort


# --- alcohol units ---


def convert_alcohol_units(cohort):
    """CHS, FOS, MESA and NOMAS record drinks per week; ARIC records grams of alcohol per week
    and CARDIA mL. Both are converted to drinks (ARIC: PMC4481602, CARDIA: PMC2842215, NOMAS:
    PMC1447604)."""
    s = cohort["studyname"]
    x = cohort["alcoholPerWeek"]
    cohort["alcoholDrinksPerWeek"] = x  # CHS, FOS, MESA, NOMAS
    cohort.loc[s == "b'aric'", "alcoholDrinksPerWeek"] = x[s == "b'aric'"] / 14  # g -> drinks
    # mL -> drinks (CARDIA protocol)
    cohort.loc[s == "b'cardia'", "alcoholDrinksPerWeek"] = x[s == "b'cardia'"] / 17.2
    # the unconverted column should not go into the imputation
    return cohort.drop(columns="alcoholPerWeek")
