"""Fits the cohort models microsim uses from the two private cohort files.
Run with: poetry run build-cohort-models --data <folder holding the files>"""

import argparse
import contextlib
import inspect
import io
import os
import shutil

import pandas as pd

from microsim_inputs.cohort import afib_prevalence as P
from microsim_inputs.cohort import checks as K
from microsim_inputs.cohort import corrections as C
from microsim_inputs.cohort.impute import impute
from microsim_inputs.cohort.load import clean_medication, join_medication, read_files
from microsim_inputs.cohort.fit import addStartColumnsCurrent
from microsim_inputs.cohort.models import afibPairs, fit_models
from microsim_inputs.cohort.prepare import prepare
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


def _show_whole_set(report, title, results, other=None, labels=("raw", "corrected")):
    """Adds every check of a whole set to the report; with other, each check of the two sets
    one after the other."""
    report.section(title)
    for name, table in results.items():
        if other is None:
            sets = [("", table)]
        else:
            sets = [(f" [{labels[0]}]", other.get(name)), (f" [{labels[1]}]", table)]
        for label, t in sets:
            if isinstance(t, str):
                report.plot(name + label, t)
            elif t is not None:
                report.table(name + label, t)


def _run(step, table):
    """Runs a step and returns (its result, what it printed)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        table = step(table)
    return table, printed.getvalue()


def _correct(report, title, correction, table, check=None, explain=None):
    """Applies a correction. With a report, adds a section: the explanation (the docstring of
    explain, default the correction), each table of check before and after side by side, and
    whatever the correction printed. check returns {caption: table}."""
    if report is None:
        return correction(table)
    before = check(table) if check else {}
    table, printed = _run(correction, table)
    after = check(table) if check else {}
    report.section(title, _first_paragraph(explain or correction))
    for caption in after:
        both = K.side_by_side(before[caption], after[caption])
        report.table(caption + ", before and after", both)
    report.note(printed)
    return table


def _first_paragraph(function):
    """The explanation of a step: the first paragraph of its docstring."""
    return inspect.cleandoc(function.__doc__).split("\n\n")[0]


def _finish(report):
    """Saves the report as text and as a page, if there is a report."""
    if report is not None:
        report.write(_plot_folder(""))


def build(dataDir, folder=None, checks=False, checksOnly=None, allChecks=False):
    """Runs the steps in order and writes one spec file per model to folder (default: the built
    folder). Returns {model name: spec}, or None when stopped by checksOnly ('raw', 'corrected'
    or 'imputed'). checks prints each correction with its explanation and its check before and
    after, then the imputation checks, and saves them as built/checks/report.txt and
    report.html. allChecks adds every check of the raw data next to the corrected data."""
    if folder is None:
        folder = BUILT_DIR
    checks = checks or checksOnly is not None
    completeCohort, medsCohort = read_files(dataDir)
    report = K.Report("Checks of the cohort data") if checks else None
    completeCohort = join_medication(completeCohort, medsCohort)

    if checks:
        report.section(
            "The data",
            "The two cohort files joined by visit, before any value is changed: six studies, one "
            "row per person and visit.",
        )
        report.table("people and visits by study", K.data_overview(completeCohort))
    if allChecks or checksOnly == "raw":
        raw = _whole_set(
            completeCohort, C.to_cohort_table(completeCohort), "raw", "alcoholPerWeek"
        )
    if checksOnly == "raw":
        _show_whole_set(report, "All checks, the files as read", raw)
        _finish(report)
        return None

    def medication(t):
        """By study, and for ARIC and CARDIA by visit: the yes/no answers, and from the drug
        classes the share on a BP drug and on a statin and the share where that is unknown."""
        names = {
            "htntx": "BP medication",
            "choltx": "cholesterol drug",
            "bpMedUsed": "on a BP drug",
            "bpMedMissing": "BP drugs unknown",
            "statinUsed": "on a statin",
            "statinMissing": "statin unknown",
        }
        return [table.rename(columns=names) for table in K.medication_by_study(t)]

    if checks:
        before = medication(completeCohort)
    completeCohort = _correct(
        report, "Medication: two sources that disagree", clean_medication, completeCohort
    )
    if checks:
        groups = ("by study", "ARIC and CARDIA by visit")
        for group, b, a in zip(groups, before, medication(completeCohort)):
            for drug, answer, classes in (
                ("BP medication", "BP medication", ["on a BP drug", "BP drugs unknown"]),
                ("statin", "cholesterol drug", ["on a statin", "statin unknown"]),
            ):
                both = {"answered yes": a[[answer]], "before": b[classes], "after": a[classes]}
                report.table(
                    f"{drug}, share of visits {group}: the yes/no answer, and the drug classes "
                    "before and after",
                    pd.concat(both, axis=1),
                )
        report.note(
            "'on a BP drug' and 'on a statin' are shares of the visits where that is known. "
            "After the step they should be close to the answers."
        )

    completeCohort = _correct(
        report,
        "BP instrument, ARIC and CARDIA",
        C.correct_random_zero_aric_cardia,
        completeCohort,
        lambda t: {"mean SBP and DBP by visit": K.bp_by_visit(t, ["aric", "cardia"])},
    )
    if checks:
        others = K.bp_by_visit(completeCohort, ["chs", "fos", "mesa", "nomas"])
        report.table("the other studies, for reference", others)

    if checks:
        dbpGap = K.chs_reading_gap(completeCohort, "dbp")
    completeCohort = _correct(
        report,
        "BP instrument, CHS",
        C.correct_chs_first_sbp,
        completeCohort,
        lambda t: {"SBP readings 1 and 2 minus the visit average, by year": K.chs_reading_gap(t)},
    )
    if checks:
        report.table("the same for DBP (already corrected, not changed)", dbpGap)

    completeCohort = _correct(
        report,
        "FOS exam 9",
        C.fill_fos_exam9_sbp,
        completeCohort,
        lambda t: {"FOS SBP by exam": K.fos_readings(t)},
    )

    if checks:
        lowDbp = int((completeCohort[["dbp1", "dbp2", "dbp3"]] < 30).sum().sum())
    completeCohort = _correct(
        report,
        "BP averages",
        C.recompute_bp_averages,
        completeCohort,
        lambda t: {"mean of the visit averages by study": K.bp_average_by_study(t)},
    )
    if checks:
        report.note(f"DBP readings under 30 set to missing: {lowDbp}")

    if checks:
        gapBefore = K.sex_gap_in_labs(completeCohort)
    completeCohort = _correct(
        report,
        "FOS gender map",
        C.reverse_fos_gender,
        completeCohort,
        lambda t: {"FOS people by sex": K.fos_gender_counts(t)},
    )
    if checks:
        report.note("enrolled in FOS: 2483 men, 2641 women")
        gapAfter = K.sex_gap_in_labs(completeCohort)
        gap = pd.concat(
            [
                gapBefore.loc[["fos"]].rename(index={"fos": "fos before"}),
                gapAfter.loc[["fos"]].rename(index={"fos": "fos after"}),
                gapAfter.drop(index="fos"),
            ]
        )
        report.table("women minus men, ages 45-60: FOS before and after, the other studies", gap)

    def creatinine(study):
        """The check of one study's creatinine, for _correct."""
        return lambda t: {f"{study} creatinine by visit and sex": K.creatinine_levels(t, study)}

    completeCohort = _correct(
        report, "Creatinine, ARIC", C.correct_aric_creatinine, completeCohort, creatinine("aric")
    )
    offsets, fosShift = C.estimate_fos_creatinine_shifts(completeCohort)
    completeCohort = _correct(
        report,
        "Creatinine, FOS",
        lambda t: C.apply_fos_creatinine_shifts(t, fosShift),
        completeCohort,
        creatinine("fos"),
        C.estimate_fos_creatinine_shifts,
    )
    if checks:
        report.table("FOS offsets by exam (FOS minus CARDIA/MESA)", offsets.round(3))
        report.note(f"shifts applied: {fosShift}")
    completeCohort = _correct(
        report, "Creatinine, CHS", C.correct_chs_creatinine, completeCohort, creatinine("chs")
    )
    if checks:
        for study in ("cardia", "mesa", "nomas"):
            report.table(
                f"{study} creatinine by visit and sex, for reference (not changed)",
                K.creatinine_levels(completeCohort, study),
            )

    completeCohort = _correct(
        report,
        "Smoking status",
        lambda t: C.fill_smoking_status(t, verbose=checks),
        completeCohort,
        lambda t: {"share of rows by smoking status (-1 = blank)": K.smoking_by_study(t)},
        C.fill_smoking_status,
    )
    if checks:
        report.note("the lines above: blank rows left after each step, total and by study")
        missing, statuses = K.dummies_lose_unknown_smoking()
        report.table(
            "why smoking status is not imputed through dummy columns: in this made-up example "
            "person 4 has an unknown status and comes back as status 0",
            statuses,
        )

    completeCohort = _correct(
        report,
        "Rows without any measurement",
        lambda t: C.drop_rows_without_measurements(t, verbose=checks),
        completeCohort,
        lambda t: {"blank smoking status rows by study": C.smoking_blanks(t)},
        C.drop_rows_without_measurements,
    )

    nBefore = len(completeCohort)
    completeCohort = _correct(
        report,
        "Limits",
        lambda t: C.apply_limits_and_ages(t, verbose=checks),
        completeCohort,
        explain=C.apply_limits_and_ages,
    )
    if checks:
        report.note(f"visits outside ages 18-110 dropped: {nBefore - len(completeCohort)}")

    cohort = C.to_cohort_table(completeCohort)
    if checks:
        smallest = K.alcohol_smallest_values(cohort, "alcoholPerWeek")

    def alcohol(t):
        """Distribution of the alcohol column by study, in whichever unit the table has."""
        col = "alcoholPerWeek" if "alcoholPerWeek" in t else "alcoholDrinksPerWeek"
        cols = ["count", "mean", "50%", "75%", "max"]
        return {"alcohol per week by study": K.alcohol_by_study(t, col)[cols]}

    cohort = _correct(report, "Alcohol units", C.convert_alcohol_units, cohort, alcohol)
    if checks:
        report.table(
            "the 10 smallest values (rows) by study before the conversion: the steps between "
            "them show the unit",
            smallest,
        )

    if checks:
        report.section(
            "AFib",
            "Atrial fibrillation is not corrected; this describes what the AFib model is fit on. "
            "It is recorded at nearly every visit and rises steeply with age. Nobody with AFib is "
            "without it at a later visit, so the model treats it as permanent and describes only "
            "the yearly chance of developing it.",
        )
        report.table("percent of visits with AFib, by age and study", K.afib_by_age(cohort))
        report.table("pairs of consecutive visits, by study", K.afib_pairs(cohort))

    if checks:
        counts, extremes = K.outliers(cohort)
        report.section(
            "Far-out values",
            "Values far outside the middle of their study's distribution on the log scale (Tukey "
            "'far out'), after the corrections. They are kept; the limits above came from this "
            "check.",
        )
        report.table("far-out rows by variable and study", counts)
        report.table("lowest and highest far-out value by variable", extremes)
        path = os.path.join(_plot_folder("corrected"), "risk_factors_by_age.png")
        report.section("Risk factors by age, after the corrections")
        report.plot("mean by age and change per year", K.riskFactorPanels(cohort, path))
    if allChecks:
        corrected = _whole_set(completeCohort, cohort, "corrected", "alcoholDrinksPerWeek")
        rename = {k: k.replace("alcoholPerWeek", "alcoholDrinksPerWeek") for k in raw}
        allRaw = {rename[k]: v for k, v in raw.items()}
    if checksOnly == "corrected":
        if allChecks:
            _show_whole_set(report, "All checks, raw next to corrected", corrected, allRaw)
        _finish(report)
        return None

    imputation, printed = _run(lambda t: impute(t, completeCohort, verbose=checks), cohort)
    imputedData = prepare(imputation)

    if checks:
        folder4 = _plot_folder("imputed")
        report.section("Imputation", _first_paragraph(impute))
        report.note(printed)
        for name, result in K.imputation_checks(imputation, imputedData, folder4).items():
            if isinstance(result, str):
                report.plot(name, result)
            else:
                report.table(name, result)
        path = os.path.join(folder4, "risk_factors_by_age.png")
        K.riskFactorPanels(imputedData, path, observed=imputation["cohort"])
        report.plot("risk factors by age: imputed table, and the measured values (dashed)", path)
        if allChecks:
            _show_whole_set(report, "All checks, raw next to corrected", corrected, allRaw)
    if checksOnly == "imputed":
        _finish(report)
        return None

    currentSpecs = fit_models(imputedData)
    afibVisits = P.prevalence_visits(imputedData)
    afibPrevalence = P.fit_afib_prevalence(afibVisits)
    currentSpecs["afibPrevalence"] = P.to_spec(afibPrevalence)
    if checks:
        report.section(
            "AFib model against the cohorts",
            "Among people without AFib at a visit, the percent with AFib at the next visit: "
            "observed, and as the fitted yearly model predicts for the same pairs.",
        )
        pairs = afibPairs(addStartColumnsCurrent(imputedData))
        report.table("by sex and age", K.afib_fit_by_age(pairs, currentSpecs["afib"]))
        report.section("AFib at the start (the baseline model)", P.__doc__)
        report.table(
            "percent of visits with AFib by sex and age: observed, and as the model fits them",
            K.afib_prevalence_fit(afibVisits, afibPrevalence["fitted"]),
        )
        _finish(report)
    os.makedirs(folder, exist_ok=True)
    for name, spec in currentSpecs.items():
        RegressionModel(**spec).write_json(os.path.join(folder, spec_file_name(name)))

    def lastValue(c):
        """The own last value coefficient of a spec; none for a model of the starting state."""
        names = [k for k in c if k.startswith(("lag", "logLag", "shiftLogLag"))]
        return c[names[0]] if names else float("nan")

    print(
        pd.DataFrame(
            {
                name: {
                    "terms": len(s["coefficients"]),
                    "own last value": lastValue(s["coefficients"]),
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
        "--all-checks",
        action="store_true",
        help="with the checks, also every check of the raw data next to the corrected data",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="also copy the spec files to microsim/data",
    )
    args = parser.parse_args()
    specs = build(
        os.path.expanduser(args.data),
        checks=args.checks or args.all_checks,
        checksOnly=args.checks_only,
        allChecks=args.all_checks,
    )
    if args.install and specs is not None:
        for name in specs:
            installed = get_absolute_datafile_path(spec_file_name(name))
            shutil.copyfile(os.path.join(BUILT_DIR, spec_file_name(name)), installed)
        print(f"installed {len(specs)} spec files in " + os.path.dirname(installed))


if __name__ == "__main__":
    main()
