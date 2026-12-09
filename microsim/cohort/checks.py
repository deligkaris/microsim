"""Checks of the cohort data: summary tables and plots, never individual rows. Every check
takes a table and returns a summary, so the same check runs before and after a correction.

Two table formats: the visit table (completeCohort, the cohort files' own column names) and the
cohort table (corrections.to_cohort_table, microsim's names; the imputed table has them too)."""

import matplotlib

matplotlib.use("Agg")  # the plots are saved, not shown

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from microsim.cohort.corrections import smoking_blanks  # noqa: E402

# --- visit table ---


def medication_by_study(completeCohort):
    """Drug classes next to the yes/no treatment answers: share on a BP drug by the classes,
    the htntx answer, share with a missing count; the same for statin and choltx.
    Returns (by study, ARIC and CARDIA by visit)."""
    count, statin = completeCohort.antiHypertensiveCount, completeCohort.statin
    medsCheck = pd.DataFrame(
        {
            "study": completeCohort.studyname.str.strip("b'"),
            "visitno": completeCohort.visitno,
            "bpMedUsed": (count > 0).where(count.notna()).astype(float),
            "htntx": completeCohort.htntx,
            "bpMedMissing": count.isna().astype(float),
            "statinUsed": statin,
            "choltx": completeCohort.choltx,
            "statinMissing": statin.isna().astype(float),
        }
    )
    byStudy = medsCheck.groupby("study").mean(numeric_only=True).drop(columns="visitno").round(2)
    byVisit = (
        medsCheck[medsCheck.study.isin(["aric", "cardia"])]
        .groupby(["study", "visitno"])
        .mean(numeric_only=True)
        .round(2)
    )
    return byStudy, byVisit


def bp_by_study(completeCohort, col, by):
    """Mean of col (sbp or dbp) by study and by visitcounter or yearsfromvisit1."""
    return completeCohort.groupby(["studyname", by])[col].mean().unstack(0).round(0)


def chs_reading_gap(completeCohort, kind="sbp"):
    """CHS, first years: mean of readings 1 and 2 minus the visit average, by year. A gap near
    15 mmHg is the uncorrected random zero."""
    cols = ["daysfromvisit1", kind + "avg", kind + "1", kind + "2"]
    chs = completeCohort.loc[completeCohort.studyname == "b'chs'", cols].copy()
    chs["year"] = (chs.daysfromvisit1 / 365.25).round().astype(int)
    # only readings 1 and 2 are used to get this mean
    chs["readings"] = chs[[kind + "1", kind + "2"]].astype(float).mean(axis=1)
    chs["gap"] = chs.readings - chs[kind + "avg"].astype(float)
    g = chs[chs.year <= 2].groupby("year")
    return pd.DataFrame(
        {
            "visits": g.size(),
            "mean " + kind + "avg": g[kind + "avg"].mean(),
            "mean of readings 1, 2": g.readings.mean(),
            "mean gap": g.gap.mean(),
        }
    ).round(1)


def fos_readings(completeCohort, kind="sbp"):
    """FOS by exam: visits with the average, visits with readings, and their means."""
    fos = completeCohort.loc[
        completeCohort.studyname == "b'fos'", ["visitno", kind, kind + "1", kind + "2", kind + "3"]
    ]
    readings = fos[[kind + "1", kind + "2", kind + "3"]].astype(float)
    g = pd.DataFrame(
        {
            "has": fos[kind].notna(),
            "hasReadings": readings.notna().any(axis=1),
            "value": fos[kind].astype(float),
            "readingsMean": readings.mean(axis=1),
        }
    ).groupby(fos.visitno)
    return pd.DataFrame(
        {
            "visits with " + kind: g.has.sum(),
            "with readings": g.hasReadings.sum(),
            "mean " + kind: g.value.mean(),
            "mean of readings": g.readingsMean.mean(),
        }
    ).round(1)


def fos_gender_counts(completeCohort):
    """FOS people by sex. Enrolled: 2483 men, 2641 women."""
    people = completeCohort.drop_duplicates("newid")
    return people[people.studyname == "b'fos'"].female0.map({0: "men", 1: "women"}).value_counts()


def sex_gap_in_labs(completeCohort):
    """Women minus men, ages 45-60, by study. A study whose signs are opposite to the others has
    its sex coding reversed."""
    markers = ["cholhdl", "creatin", "trig", "sbp", "dbp", "glucosef"]
    d = completeCohort.assign(
        study=completeCohort.studyname.str.strip("b'"),
        age=completeCohort.age0 + completeCohort.daysfromvisit1 / 365,
    )
    d = d[d.age.between(45, 60)]
    means = d.groupby(["study", "female0"])[markers].mean().unstack("female0")
    gap = means.xs(1, axis=1, level="female0") - means.xs(0, axis=1, level="female0")
    return gap.round(2)


def creatinine_levels(completeCohort, study):
    """Mean creatinine by visit and sex in one study, with the number of rows and mean age."""
    cr = completeCohort[completeCohort.creatin.notna()].copy()
    cr["age"] = cr.age0 + cr.daysfromvisit1 / 365
    cr["sex"] = cr.female0.map({0: "men", 1: "women"})
    a = cr[cr.studyname == f"b'{study}'"]
    level = a.pivot_table(index="visitno", columns="sex", values="creatin")
    level.insert(0, "age", a.groupby("visitno").age.mean())
    level.insert(0, "n", a.groupby("visitno").size())
    return level.round(3)


def smoking_by_study(completeCohort):
    """Share of rows by smoking status (-1 = blank) in each study."""
    return pd.crosstab(
        completeCohort.studyname, completeCohort.smokestatus.fillna(-1), normalize="index"
    ).round(2)


def dummies_lose_unknown_smoking():
    """A made-up example of why smoking status is not imputed through dummy columns: the person
    with an unknown status gets three zeros, which MICE sees as known, and comes back as status
    0."""
    cohort = pd.DataFrame({"id": [1, 2, 3, 4], "smokingStatus": [0, 1, 2, np.nan]})
    cohort = pd.concat([cohort, pd.get_dummies(cohort["smokingStatus"], prefix="smoke")], axis=1)
    cohort = cohort.drop(columns="smokingStatus")
    missing = cohort.isna().sum()  # what MICE sees
    cohort["smokingStatus"] = (
        cohort[["smoke_0.0", "smoke_1.0", "smoke_2.0"]].idxmax(axis=1).str[-3]
    )
    return missing, cohort[["id", "smokingStatus"]]


STUDIES = ["aric", "cardia", "chs", "fos", "mesa", "nomas"]


def visit_table_checks(completeCohort):
    """The whole set of checks of a visit table, {title: table}."""
    out = {}
    byStudy, byVisit = medication_by_study(completeCohort)
    out["medication by study"] = byStudy
    out["medication, ARIC and CARDIA by visit"] = byVisit
    for col in ("dbp", "sbp"):
        for by in ("visitcounter", "yearsfromvisit1"):
            out[f"mean {col} by study and {by}"] = bp_by_study(completeCohort, col, by)
    for kind in ("sbp", "dbp"):
        out[f"CHS {kind}: readings minus average, first years"] = chs_reading_gap(
            completeCohort, kind
        )
        out[f"FOS {kind} by exam"] = fos_readings(completeCohort, kind)
    out["FOS people by sex (enrolled: 2483 men, 2641 women)"] = fos_gender_counts(completeCohort)
    out["women minus men, ages 45-60"] = sex_gap_in_labs(completeCohort)
    for study in STUDIES:
        out[f"creatinine by visit, {study}"] = creatinine_levels(completeCohort, study)
    out["smoking status by study (-1 = blank)"] = smoking_by_study(completeCohort)
    out["blank smoking status rows by study"] = smoking_blanks(completeCohort)
    return out


# --- cohort table (also the imputed table) ---


def _with_age(cohort):
    """The table with an age column (base age + years since the first visit) if it has none."""
    if "age" in cohort:
        return cohort
    return cohort.assign(age=cohort.baseAge + cohort.daysfromvisit1 / 365)


def alcohol_by_study(cohort, col="alcoholDrinksPerWeek"):
    """Distribution of the alcohol column overall and by study; different units show here."""
    overall = cohort[col].describe().to_frame("all").T
    return pd.concat([overall, cohort.groupby("studyname")[col].describe()]).round(2)


def alcohol_smallest_values(cohort, col="alcoholDrinksPerWeek"):
    """The 10 smallest distinct values of the alcohol column and how many rows have each, by
    study: the steps between them show the unit a study used."""
    out = {}
    for study in STUDIES:
        x = cohort.loc[cohort["studyname"] == f"b'{study}'", col]
        counts = x.value_counts().sort_index().head(10)
        out[study] = pd.Series([f"{v:g} ({n})" for v, n in counts.items()], dtype=object)
    return pd.DataFrame(out).fillna("")


def outliers(cohort, alcoholCol="alcoholDrinksPerWeek"):
    """Tukey 'far out' values on the log scale within each study, plus negatives.
    Returns (flagged rows by variable and study, lowest and highest flagged value by variable)."""
    cols = [
        "age",
        "sbp",
        "dbp",
        "bmi",
        "totChol",
        "hdl",
        "ldl",
        "trig",
        "glucosef",
        "a1c",
        "waist",
        "creatinine",
        alcoholCol,
    ]
    d = _with_age(cohort)
    with np.errstate(divide="ignore", invalid="ignore"):
        # log scale; 0 -> -inf, negative -> NaN
        x = np.log(d[cols[:-1]]).join(np.log1p(d[alcoholCol]))
    grp = x.groupby(d.studyname)
    # quartiles within each study
    q1, q3 = grp.transform("quantile", 0.25), grp.transform("quantile", 0.75)
    iqr = q3 - q1
    # Tukey "far out", plus negatives (can't be logged)
    out = (x < q1 - 3 * iqr) | (x > q3 + 3 * iqr) | (d[cols] < 0)
    counts = out.groupby(d.studyname).sum().T  # outlier rows: variable x study
    extremes = {}
    for v in cols:
        f = d.loc[out[v], v].astype(float)  # flagged values
        lo, hi = f[f < d[v].median()], f[f > d[v].median()]
        extremes[v] = {"lowest flagged": lo.min(), "highest flagged": hi.max()}
    return counts, pd.DataFrame(extremes).T.round(2)


RF = [
    "sbp",
    "dbp",
    "totChol",
    "hdl",
    "ldl",
    "trig",
    "bmi",
    "waist",
    "glucosef",
    "a1c",
    "creatinine",
    "alcoholDrinksPerWeek",
    "antiHypertensiveCount",
    "statin",
    "afib",
    "anyPhysicalActivity",
    "currentSmoker",
]
BINARY = {"statin", "afib", "anyPhysicalActivity", "currentSmoker"}  # shown as shares, no IQR band


def riskFactorPanels(df, path, observed=None, vars=RF, binW=2, minN=200):
    """Per risk factor: mean by age (IQR band) and within-person change per year by midpoint age
    (95% CI), saved to path. observed: a second table drawn as a dashed line (the cohort table
    before the imputation when df is the imputed one)."""

    def prep(x):
        """Sorted table, its people, and per visit: years since the previous visit, the age bin of
        the midpoint, the age bin."""
        x = _with_age(x).sort_values(["id", "age"]).copy()
        if "smokingStatus" in x:
            x["currentSmoker"] = (
                (x.smokingStatus.astype(float) == 2).astype(float).where(x.smokingStatus.notna())
            )
        g = x.groupby("id")
        dt = g.age.diff()
        ok = dt > 0.5
        return (
            x,
            g,
            dt[ok],
            ((x.age - dt / 2) // binW * binW + binW / 2)[ok],
            x.age // binW * binW + binW / 2,
        )

    def stats(x, by):
        """Mean, quartiles and SE of x by bin, for bins with at least minN rows."""
        grp = x.dropna().groupby(by.loc[x.dropna().index])
        t = grp.agg(["mean", "sem", "size"]).join(grp.quantile([0.25, 0.75]).unstack())
        return t[t["size"] >= minN]

    sets = [(prep(df), "C0", "-", "imputed" if observed is not None else "values")] + (
        [(prep(observed), "C3", "--", "observed only")] if observed is not None else []
    )
    vars = [v for v in vars if v in sets[0][0][0]]
    fig, axes = plt.subplots(len(vars), 2, figsize=(12, 2.8 * len(vars)), squeeze=False)
    for (axL, axR), v in zip(axes, vars):
        binary = v in BINARY
        for (x, g, dt, midBin, ageBin), color, style, label in sets:
            if v not in x:
                continue
            col = x[v].astype(float)
            s = stats(col, ageBin)
            axL.plot(s.index, s["mean"], style, color=color, label=label)
            # no IQR band for counts
            if (
                v not in BINARY | {"alcoholDrinksPerWeek", "antiHypertensiveCount"}
                and style == "-"
            ):
                axL.fill_between(s.index, s[0.25], s[0.75], color=color, alpha=0.2)
            c = stats((g[v].diff().astype(float).loc[dt.index] / dt), midBin)
            axR.plot(c.index, c["mean"], style, color=color)
            if style == "-":
                axR.fill_between(
                    c.index,
                    c["mean"] - 1.96 * c["sem"],
                    c["mean"] + 1.96 * c["sem"],
                    color=color,
                    alpha=0.2,
                )
        axL.set_title(f"{v}: mean by age" + ("" if binary else " (IQR)"), fontsize=9)
        axR.set_title(f"{v}: change per year", fontsize=9)
        axR.axhline(0, color="grey", lw=0.8)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("age")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def cohort_table_checks(cohort, plotPath, alcoholCol="alcoholDrinksPerWeek", observed=None):
    """The whole set of checks of a cohort table, {title: table}. alcoholCol: the alcohol column
    of this table (alcoholPerWeek, in each study's own unit, before the conversion)."""
    out = {}
    out[f"{alcoholCol} overall and by study"] = alcohol_by_study(cohort, alcoholCol)
    out[f"{alcoholCol}: 10 smallest values (rows) by study"] = alcohol_smallest_values(
        cohort, alcoholCol
    )
    counts, extremes = outliers(cohort, alcoholCol)
    out["far-out rows by variable and study"] = counts
    out["lowest and highest far-out value by variable"] = extremes
    view = cohort.rename(columns={alcoholCol: "alcoholDrinksPerWeek"})
    if observed is not None:
        observed = observed.rename(columns={alcoholCol: "alcoholDrinksPerWeek"})
    out["risk factors by age, plot"] = riskFactorPanels(view, plotPath, observed=observed)
    return out


# --- the imputation ---


def imputation_checks(imputation, imputedData, plotFolder):
    """imputation: what impute.impute returns; imputedData: what prepare.prepare returns."""
    cohort, miceData = imputation["cohort"], imputation["miceData"]
    imputedCohort, studyMap = imputation["imputedCohort"], imputation["studyMap"]
    out = {}
    study = cohort["id"].map(studyMap.set_index("id").studyname).str.strip("b'")
    for v in ["trig", "ldl", "a1c"]:
        imp = miceData[v].isna()
        out[f"{v}: observed and imputed means by study"] = pd.DataFrame(
            {
                "observed mean": imputedCohort.data[v][~imp].groupby(study[~imp]).mean(),
                "imputed mean": imputedCohort.data[v][imp].groupby(study[imp]).mean(),
                "share imputed": imp.groupby(study).mean(),
            }
        ).round(2)
    num = [
        "age",
        "sbp",
        "dbp",
        "totChol",
        "hdl",
        "ldl",
        "trig",
        "bmi",
        "waist",
        "glucosef",
        "a1c",
        "creatinine",
        "alcoholDrinksPerWeek",
    ]
    cols = ["mean", "1%", "50%", "99%"]
    q = [0.01, 0.5, 0.99]
    out["before and after the imputation"] = pd.concat(
        {
            "before": cohort[num].describe(percentiles=q).T[cols],
            "after": imputedCohort.data[num].describe(percentiles=q).T[cols],
        }
    )
    out["shares before the imputation"] = (
        cohort[["anyPhysicalActivity", "statin", "afib"]].mean().round(3)
    )
    # NaN = to be imputed
    out["smoking status before the imputation"] = cohort.smokingStatus.value_counts(
        dropna=False, normalize=True
    ).round(3)
    fig = imputedCohort.plot_fit_obs("creatinine")
    path = f"{plotFolder}/creatinine_fitted_vs_observed.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    out["creatinine, fitted against observed, plot"] = path
    out["creatinine after the imputation"] = imputedCohort.data.creatinine.describe()
    cardiaIds = studyMap.loc[studyMap.studyname == "b'cardia'", "id"]
    cc = imputedData[imputedData.id.isin(cardiaIds)].sort_values(["id", "age"])
    cc["visit"] = cc.groupby("id").cumcount()
    out["CARDIA dbp by visit, after the imputation"] = cc.groupby("visit").dbp.agg(
        ["mean", "count"]
    )
    out["physical activity after the imputation"] = imputedData.anyPhysicalActivity.value_counts(
        normalize=True
    )
    return out


def show(title, results, other=None, labels=("before", "after")):
    """Prints {check: table}; with other, each check of the two sets one after the other."""
    print(f"\n{'=' * 8} {title} {'=' * 8}")
    for name, table in results.items():
        print(f"\n--- {name}")
        if other is None:
            print(table.to_string() if hasattr(table, "to_string") else table)
            continue
        for label, t in zip(labels, (other.get(name), table)):
            print(f"[{label}]")
            if t is None:
                print("not available at this stage")
            else:
                print(t.to_string() if hasattr(t, "to_string") else t)
