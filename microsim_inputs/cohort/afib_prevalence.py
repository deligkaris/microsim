"""The baseline AFib model: who has atrial fibrillation when a person is created (NHANES did not
record it). A logistic model of AFib at a cohort visit. The cohorts give the pattern (age,
gender, race, smoking, BP medication); their level is too low, because AFib is undercounted at
visits, so microsim adds a shift to the intercept that matches GBD prevalence
(calibration.fit_afib_prevalence_shift).

The form:
- Age and age squared, each also times gender. Prevalence rises steeply and flattens at the
  oldest ages, and the gap between men and women narrows. After the shift the model is within
  about 1 point of GBD by age and gender in NHANES 2017.
- On BP medication: by far the strongest further predictor, in every study. It partly reflects
  the treatment of AFib itself (rate-control drugs are counted as BP drugs), so it says who is
  likely to have AFib, not that treating blood pressure causes it.
- Left out: SBP (negative in every study, for the same reason: people with AFib are on drugs
  that lower it), BMI (small, and gone once BP medication is in) and DBP (mixed signs)."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from microsim_inputs.cohort.fit import asSpec


def prevalence_visits(imputedData):
    """The visits the model is fit on: those of the prepared table (prepare.prepare) with AFib
    recorded. Adds `hasAfib` and `study`."""
    visits = imputedData[imputedData.obsAfib].copy()
    visits["hasAfib"] = (visits.afib.astype(float) >= 0.5) * 1.0
    visits["study"] = visits.studyname.str.strip("b'")
    return visits


def _design(visits, studies):
    """The model matrix: intercept, smoking, race, gender, the age terms ("x#gender" is x times
    gender, 1 men, 2 women, as in microsim's inputs), on BP medication, and a dummy for each of
    the given studies."""
    cols = {"Intercept": np.ones(len(visits))}
    for lev in ["1", "2"]:
        cols[f"smokingStatus[T.{lev}]"] = (visits.smokingStatus.astype(str) == lev).to_numpy(float)
    for lev in ["3", "4", "5"]:
        cols[f"raceEthnicity[T.{lev}]"] = (visits.raceEthnicity.astype(str) == lev).to_numpy(float)
    age, gender = visits.age.to_numpy(float), visits.gender.to_numpy(float)
    cols["gender"] = gender
    cols["age"], cols["squareAge"] = age, age**2
    cols["age#gender"], cols["squareAge#gender"] = age * gender, age**2 * gender
    count = visits.antiHypertensiveCount.astype(float).round()
    cols["anyAntiHypertensive"] = (count >= 1).to_numpy(float)
    for study in studies:
        cols["study_" + study] = (visits.study == study).to_numpy(float)
    return pd.DataFrame(cols, index=visits.index)


def fit_afib_prevalence(visits):
    """Logistic regression of AFib at a visit. Study is a fixed effect (the first study is the
    reference), averaged out at export. Returns a dict with the coefficients (`beta`), their
    standard errors (`se`), the study dummy names and each study's share of the visits, and the
    fitted chance of each visit (`fitted`)."""
    studies = sorted(visits.study.unique())[1:]
    result = sm.GLM(visits.hasAfib, _design(visits, studies), family=sm.families.Binomial()).fit()
    names = ["study_" + s for s in studies]
    return {
        "beta": dict(result.params),
        "se": dict(result.bse),
        "studyNames": names,
        "studyShare": {name: float((visits.study == name[6:]).mean()) for name in names},
        "fitted": result.fittedvalues,
    }


def to_spec(fit):
    """The fit as a spec for microsim, at the average study. The intercept is the cohorts'; the
    shift to the GBD level is added in microsim (risk_factors/afib_model.py)."""
    b, se = fit["beta"], fit["se"]
    co = {k: float(x) for k, x in b.items() if not k.startswith("study_")}
    co["Intercept"] += float(sum(fit["studyShare"][s] * b[s] for s in fit["studyNames"]))
    spec = asSpec(co, 1.0)
    spec["coefficient_standard_errors"] = {k: float(se[k]) for k in co}
    return spec
