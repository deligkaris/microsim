import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import logit, expit

from microsim.common.data_loader import load_model_spec
from microsim.outcomes.outcome import OutcomeType
from microsim.reference import GBD
from microsim.outcomes.cv_model import CVPrevalenceModel
from microsim.outcomes.stroke_partition_model import StrokePrevalenceModel
from microsim.risk_factors.gender import NHANESGender
from microsim.risk_factors.risk_factor import DynamicRiskFactorsType

"""Analytic fits of prevalence model coefficients to the external reference rates in
   GBD.prevalence. Workflow: update GBD.prevalence, run the fit, bake the
   returned values into the model's _coefficients; test_calibration enforces agreement.
   Distinct from PopulationFactory.calibrate_prevalence, which empirically root-finds a
   riskScaling on a constructed population.

   STATUS 2026-12-10: GBD.prevalence now holds the figures for 2019. The coefficients in the
   models are still the fits to the 1999 figures (no longer kept), so the fits here do not
   return them until the models are refit; the tests that enforce agreement are off until then.
   GBD has no separate MI figures: ischemic heart disease stands in for MI."""

# the age groups the fits use, as the 1999 fits did
FIT_AGE_GROUPS = ["50-54", "55-59", "60-64", "65-69", "70-74"]
MI_REFERENCE = "ischemicHeartDisease"


def _reference(name):
    """GBD.prevalence of a condition, {sex: {age group: share}}, for the age groups of the fits."""
    table = GBD.prevalence[name]
    return {sex: {group: byAge[group] for group in FIT_AGE_GROUPS} for sex, byAge in table.items()}


def _age_group_midpoint(group):
    """ "50-54" -> 52.0, the low bound plus 2, the midpoint convention of the fits."""
    lo, hi = group.split("-")
    return float(lo) + 2.0


def _fit_logit_linear(ratesByAgeGroup):
    """OLS of logit(rate) on age-group midpoints.
    Returns {"Intercept": ..., "age": ...}, the shape the prevalence models bake."""
    ages = np.array([_age_group_midpoint(group) for group in ratesByAgeGroup])
    rates = np.array(list(ratesByAgeGroup.values()))
    slope, intercept = np.polyfit(ages, logit(rates), 1)
    return {"Intercept": float(intercept), "age": float(slope)}


def fit_cv_prevalence():
    """Fits CVPrevalenceModel._coefficients to the GBD CV rates in GBD.prevalence,
    per gender."""
    reference = _reference(OutcomeType.CARDIOVASCULAR.value)
    return {gender: _fit_logit_linear(reference[gender.name.lower()]) for gender in NHANESGender}


def fit_stroke_prevalence(cvCoefficients=None):
    """Fits StrokePrevalenceModel._coefficients to the GBD stroke rates in
    GBD.prevalence, per gender. The fitted quantity is the probability of stroke
    conditional on prevalent CV, so each GBD rate is divided by the CV model probability
    first: cvCoefficients defaults to CVPrevalenceModel._coefficients and must be
    refit before this whenever the CV rates change."""
    if cvCoefficients is None:
        cvCoefficients = CVPrevalenceModel._coefficients
    reference = _reference(OutcomeType.STROKE.value)
    coefficients = dict()
    for gender in NHANESGender:
        rates = reference[gender.name.lower()]
        cv = cvCoefficients[gender]
        conditionalRates = dict()
        for group, rate in rates.items():
            cvProbability = expit(cv["Intercept"] + cv["age"] * _age_group_midpoint(group))
            q = rate / cvProbability
            if q >= 1.0:
                raise ValueError(
                    f"stroke rate {rate} in {gender.name.lower()} {group} exceeds the CV "
                    f"prevalence {cvProbability:.4f}; conditional probability is unfittable."
                )
            conditionalRates[group] = q
        coefficients[gender] = _fit_logit_linear(conditionalRates)
    return coefficients


def fit_prevalence_scaling_to_stroke_mi(verbose=True):
    """Finds the pair of prevalence riskScalings on CV and STROKE that makes the realized
    stroke AND MI prevalences jointly match the GBD rates in GBD.prevalence as well
    as two scalars can. The MI partition model is untouched (MI = prevalent CV without
    prevalent stroke), so stroke + MI = CV: under these scalings the seeded CV prevalence
    is the GBD stroke+MI level, not the GBD all-CVD level the CV coefficients were fit to.
    Closed-form since both models use only age and gender: least squares over
    (ln sCv, ln sStroke) on the 20 stroke and MI cells.
    Returns {OutcomeType.CARDIOVASCULAR: sCv, OutcomeType.STROKE: sStroke}."""
    strokeReference = _reference(OutcomeType.STROKE.value)
    miReference = _reference(MI_REFERENCE)

    cells = []  # (cvLp, strokeLp, strokeTarget, miTarget) per gender and age group
    for gender in NHANESGender:
        cv = CVPrevalenceModel._coefficients[gender]
        stroke = StrokePrevalenceModel._coefficients[gender]
        strokeRates = strokeReference[gender.name.lower()]
        miRates = miReference[gender.name.lower()]
        for group in strokeRates:
            mid = _age_group_midpoint(group)
            cells.append(
                (
                    cv["Intercept"] + cv["age"] * mid,
                    stroke["Intercept"] + stroke["age"] * mid,
                    strokeRates[group],
                    miRates[group],
                    gender,
                    group,
                )
            )

    def residuals(logScalings):
        logSCv, logSStroke = logScalings
        res = []
        for cvLp, strokeLp, strokeTarget, miTarget, _, _ in cells:
            pCv = expit(cvLp + logSCv)
            q = expit(strokeLp + logSStroke)
            res += [pCv * q - strokeTarget, pCv * (1.0 - q) - miTarget]
        return res

    solution = least_squares(residuals, x0=[0.0, 0.0])
    sCv, sStroke = float(np.exp(solution.x[0])), float(np.exp(solution.x[1]))

    if verbose:
        print(f"sCv={sCv:.4f} sStroke={sStroke:.4f}")
        print(f"{'gender':>8}{'group':>8}{'stroke':>9}{'gbd':>8}{'mi':>9}{'gbd':>8}")
        for cvLp, strokeLp, strokeTarget, miTarget, gender, group in cells:
            pCv = expit(cvLp + solution.x[0])
            q = expit(strokeLp + solution.x[1])
            print(
                f"{gender.name.lower():>8}{group:>8}{pCv * q:>9.4f}{strokeTarget:>8.4f}"
                f"{pCv * (1.0 - q):>9.4f}{miTarget:>8.4f}"
            )

    return {OutcomeType.CARDIOVASCULAR: sCv, OutcomeType.STROKE: sStroke}


def afib_prevalence_reference(age, gender):
    """GBD.prevalence of AFib for each of the given ages and genders (NHANESGender values): the
    share of the person's gender and 5-year age group; 0 where GBD has no figure."""
    shares = GBD.prevalence[DynamicRiskFactorsType.AFIB.value]
    out = []
    for a, g in zip(age, gender):
        low = int(min(5 * (a // 5), 95))
        group = "95+" if low == 95 else f"{low}-{low + 4}"
        out.append(shares["male" if g == NHANESGender.MALE else "female"].get(group, 0.0))
    return np.array(out)


def afib_prevalence_linear_predictor(coefficients, df):
    """The linear predictor of the AFib prevalence spec (microsim_inputs/cohort/afib_prevalence.py)
    for the rows of an NHANES dataframe with microsim's column names, without any intercept
    shift."""
    age, gender = df["age"].to_numpy(float), df["gender"].to_numpy(float)
    race, smoking = df["raceEthnicity"].to_numpy(int), df["smokingStatus"].to_numpy(int)
    values = {
        "Intercept": 1.0,
        "gender": gender,
        "age": age,
        "squareAge": age**2,
        "age#gender": age * gender,
        "squareAge#gender": age**2 * gender,
        "anyAntiHypertensive": (df["antiHypertensiveCount"].to_numpy(float) > 0) * 1.0,
        **{f"smokingStatus[T.{level}]": (smoking == level) * 1.0 for level in (1, 2)},
        **{f"raceEthnicity[T.{level}]": (race == level) * 1.0 for level in (3, 4, 5)},
    }
    return sum(coefficient * values[name] for name, coefficient in coefficients.items())


AFIB_SHIFT_YEAR = 2017  # the NHANES survey year closest to the year of the GBD figures


def fit_afib_prevalence_shift(year=AFIB_SHIFT_YEAR):
    """The number added to the intercept of the AFib prevalence spec (fit on the cohorts, whose
    level is too low) so that the survey-weighted share of NHANES adults of the given year with
    AFib equals the share GBD.prevalence implies for their age and gender mix. Exact arithmetic
    on the NHANES file, no simulation. Bake the result into AFibPrevalenceModel._interceptShift;
    test_calibration enforces agreement."""
    from microsim.population.population_factory import PopulationFactory

    df = PopulationFactory.get_nhanesDf()
    df = df[(df["year"] == year) & (df["age"] >= 18)]
    weights = df["WTINT2YR"].to_numpy(float)
    spec = load_model_spec("afibPrevalenceCohortModel")
    lp = afib_prevalence_linear_predictor(spec["coefficients"], df)
    target = np.average(
        afib_prevalence_reference(df["age"].to_numpy(), df["gender"].to_numpy()), weights=weights
    )
    return float(
        brentq(lambda shift: np.average(expit(lp + shift), weights=weights) - target, -10, 10)
    )
