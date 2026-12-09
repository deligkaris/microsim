"""Fits the cohort models microsim uses from the two private cohort files.
Run with: poetry run build-cohort-models --data <folder holding the files>"""

import argparse
import os
import shutil

import pandas as pd

from microsim.cohort import checks as K
from microsim.cohort import corrections as C
from microsim.cohort.impute import impute
from microsim.cohort.load import clean_medication, join_medication, read_files
from microsim.cohort.models import fit_models
from microsim.cohort.prepare import prepare
from microsim.common.data_loader import get_absolute_datafile_path
from microsim.regression_models.regression_model import RegressionModel

# the fitted specs, and the check plots when requested (ignored by git); microsim reads data/
BUILT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "built")


def spec_file_name(name):
    """File name of a model's spec, as microsim reads it from data/."""
    return f"{name}CohortModelSpec.json"


def _plot_folder(point):
    """The folder for the plots of one check point (raw, corrected, imputed); created if
    missing."""
    folder = os.path.join(BUILT_DIR, "checks", point)
    os.makedirs(folder, exist_ok=True)
    return folder


def _whole_set(completeCohort, cohort, point, alcoholCol):
    """Every check of the visit table and of the cohort table made from it."""
    results = K.visit_table_checks(completeCohort)
    path = os.path.join(_plot_folder(point), "risk_factors_by_age.png")
    results.update(K.cohort_table_checks(cohort, path, alcoholCol))
    return results


def _around(checks, title, check, correction, table):
    """Applies a correction; with checks, prints its check before and after. check returns a
    table or {name: table}."""

    def named(result):
        """A check's result as {name: table}."""
        return result if isinstance(result, dict) else {"check": result}

    before = named(check(table)) if checks else None
    if checks:
        print(f"\n>>> correction: {title}")
    table = correction(table)
    if checks:
        K.show(title, named(check(table)), before)
    return table


def build(dataDir, folder=None, checks=False, checksOnly=None):
    """Runs the steps in order and writes one spec file per model to folder (default: the built
    folder). Returns {model name: spec}, or None when stopped by checksOnly ('raw',
    'corrected'). checks prints the check tables and saves the plots."""
    if folder is None:
        folder = BUILT_DIR
    checks = checks or checksOnly is not None
    completeCohort, medsCohort = read_files(dataDir)
    completeCohort = join_medication(completeCohort, medsCohort)

    # point 1: the two files joined by visit, no value changed
    if checks:
        raw = _whole_set(
            completeCohort, C.to_cohort_table(completeCohort), "raw", "alcoholPerWeek"
        )
        K.show("RAW: the files as read", raw)
    if checksOnly == "raw":
        return None

    # point 2: each correction, with its own check before and after
    def bp(t):
        """Mean SBP and DBP by study, by visit and by years since the first visit."""
        return {
            f"{col} by {by}": K.bp_by_study(t, col, by)
            for col in ("dbp", "sbp")
            for by in ("visitcounter", "yearsfromvisit1")
        }

    def medication(t):
        """The medication check, by study and for ARIC and CARDIA by visit."""
        return dict(zip(("by study", "ARIC, CARDIA by visit"), K.medication_by_study(t)))

    def fosGender(t):
        """FOS people by sex, and the women minus men differences in the labs by study."""
        return {"FOS people": K.fos_gender_counts(t), "women minus men": K.sex_gap_in_labs(t)}

    completeCohort = _around(
        checks,
        "medication against the yes/no answers",
        medication,
        clean_medication,
        completeCohort,
    )
    completeCohort = _around(
        checks, "BP, ARIC and CARDIA", bp, C.correct_random_zero_aric_cardia, completeCohort
    )
    completeCohort = _around(
        checks, "BP, CHS first SBP readings", K.chs_reading_gap, C.correct_chs_first_sbp,
        completeCohort,
    )  # fmt: skip
    completeCohort = _around(
        checks, "BP, FOS exam 9 SBP readings", K.fos_readings, C.fill_fos_exam9_sbp, completeCohort
    )
    completeCohort = _around(checks, "BP averages", bp, C.recompute_bp_averages, completeCohort)
    completeCohort = _around(
        checks, "FOS gender map", fosGender, C.reverse_fos_gender, completeCohort
    )
    completeCohort = _around(
        checks, "creatinine, ARIC", lambda t: K.creatinine_levels(t, "aric"),
        C.correct_aric_creatinine, completeCohort,
    )  # fmt: skip
    offsets, fosShift = C.estimate_fos_creatinine_shifts(completeCohort)
    if checks:
        print("\nFOS creatinine offsets by exam (FOS minus CARDIA/MESA)")
        print(offsets.round(3))
        print("shifts to apply:", fosShift)
    completeCohort = _around(
        checks, "creatinine, FOS", lambda t: K.creatinine_levels(t, "fos"),
        lambda t: C.apply_fos_creatinine_shifts(t, fosShift), completeCohort,
    )  # fmt: skip
    completeCohort = _around(
        checks, "creatinine, CHS", lambda t: K.creatinine_levels(t, "chs"),
        C.correct_chs_creatinine, completeCohort,
    )  # fmt: skip
    if checks:
        missing, statuses = K.dummies_lose_unknown_smoking()
        print("\nwhy smoking status is not imputed through dummy columns (made-up example)")
        print(missing, statuses, sep="\n")
    completeCohort = _around(
        checks, "smoking status", K.smoking_by_study,
        lambda t: C.fill_smoking_status(t, verbose=checks), completeCohort,
    )  # fmt: skip
    completeCohort = _around(
        checks, "rows without any measurement", C.smoking_blanks,
        lambda t: C.drop_rows_without_measurements(t, verbose=checks), completeCohort,
    )  # fmt: skip
    completeCohort = C.apply_limits_and_ages(completeCohort, verbose=checks)
    cohort = C.to_cohort_table(completeCohort)
    if checks:
        beforeUnits = K.alcohol_by_study(cohort, "alcoholPerWeek")
    cohort = C.convert_alcohol_units(cohort)
    if checks:
        K.show("alcohol units", {"check": K.alcohol_by_study(cohort)}, {"check": beforeUnits})

    # point 3: after all corrections, next to point 1
    if checks:
        corrected = _whole_set(completeCohort, cohort, "corrected", "alcoholDrinksPerWeek")
        rename = {k: k.replace("alcoholPerWeek", "alcoholDrinksPerWeek") for k in raw}
        K.show(
            "CORRECTED, next to RAW",
            corrected,
            {rename[k]: v for k, v in raw.items()},
            labels=("raw", "corrected"),
        )
    if checksOnly == "corrected":
        return None

    imputation = impute(cohort, completeCohort, verbose=checks)
    imputedData = prepare(imputation)

    # point 4: after the imputation, next to point 3
    if checks:
        folder4 = _plot_folder("imputed")
        imputed = K.cohort_table_checks(
            imputedData,
            os.path.join(folder4, "risk_factors_by_age.png"),
            observed=imputation["cohort"],
        )
        K.show("IMPUTED, next to CORRECTED", imputed, corrected, labels=("corrected", "imputed"))
        K.show("IMPUTATION", K.imputation_checks(imputation, imputedData, folder4))
    if checksOnly == "imputed":
        return None

    currentSpecs = fit_models(imputedData)
    os.makedirs(folder, exist_ok=True)
    for name, spec in currentSpecs.items():
        RegressionModel(**spec).write_json(os.path.join(folder, spec_file_name(name)))

    def lastValue(c):
        """Name of the own last value coefficient of a spec."""
        return [k for k in c if k.startswith(("lag", "logLag", "shiftLogLag"))][0]

    print(
        pd.DataFrame(
            {
                name: {
                    "terms": len(s["coefficients"]),
                    "own last value": s["coefficients"][lastValue(s["coefficients"])],
                    "yearly noise SD": s["residual_standard_deviation"],
                }
                for name, s in currentSpecs.items()
            }
        )
        .T.round(4)
        .to_string()
    )
    print("wrote " + folder)
    return currentSpecs


def main():
    """The build-cohort-models command."""
    parser = argparse.ArgumentParser(description="Fit the cohort models from the cohort files.")
    parser.add_argument(
        "--data", required=True, help="folder holding combinedCohort.dta and meds.dta"
    )
    parser.add_argument(
        "--checks",
        action="store_true",
        help="print the check tables and save the plots: raw, around each correction, "
        "corrected, imputed",
    )
    parser.add_argument(
        "--checks-only",
        nargs="?",
        const="corrected",
        choices=["raw", "corrected", "imputed"],
        help="run the checks up to this point and stop, without fitting (default: corrected)",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="also copy the spec files to microsim/data",
    )
    args = parser.parse_args()
    specs = build(os.path.expanduser(args.data), checks=args.checks, checksOnly=args.checks_only)
    if args.install and specs is not None:
        for name in specs:
            installed = get_absolute_datafile_path(spec_file_name(name))
            shutil.copyfile(os.path.join(BUILT_DIR, spec_file_name(name)), installed)
        print(f"installed {len(specs)} spec files in " + os.path.dirname(installed))


if __name__ == "__main__":
    main()
