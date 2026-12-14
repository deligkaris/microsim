# Known Issues

What is known to be off in microsim, what was looked at and left on purpose, and what is planned.
Each entry says what the issue is, the evidence, where it is in the code, and its status.

Status words:
- **open**: nobody has decided what to do
- **needs a decision**: the fix depends on a modelling choice
- **planned**: will be done, not started
- **deliberate**: looked at and left as it is

Numbers come from simulation runs and change a little from run to run. Edit or remove an entry in
the same commit that resolves it.

## 1. Risk factors over time

Check: `Validation.nhanes_over_time()` advances NHANES 1999 adults 18 years and compares them with
NHANES 2017 (`validation.py`); the by-group tables mark the cells that are off. About 55 of 336 cells
are marked, 26 of them on the mean. The model forms are in `microsim/risk_factors/claude.md`.

| # | Issue | Evidence | Status |
|---|---|---|---|
| 1.1 | SBP is low | about 5.5 mmHg, mostly under age 56 | open. Cohorts differ from the US population |
| 1.2 | Triglycerides are high | about 19 mg/dL | deliberate. US triglycerides fell over these years (geometric mean 123 to 97 mg/dL, 1999-2000 to 2013-2014, Rosinger 2017 in `microsim/reference/papers.py`) and the models have no calendar time (see the comment in `risk_factors/cohort_risk_model_repository.py`) |
| 1.3 | Physical activity is low at ages 66+ | 12 to 23 points | open |
| 1.4 | Total cholesterol and LDL are high in women aged 36-45 | about 0.3 SD | open |
| 1.5 | Spread | HDL about 20% too wide; A1c and creatinine too narrow | open |
| 1.6 | A1c at 6.5 or more | 16.6% vs 13.7% | open. Known cost of the `diabetes` term in the A1c model |
| 1.7 | BP medication at ages 66+ | slightly high | open |
| 1.8 | Alcohol | regular drinkers (1+ drinks a week) 33% vs 36%; about 12 points low in Black and Hispanic adults. People who start with under 1 drink a week count as non-drinkers after the first year unless they become regular drinkers. The cohorts record few amounts under 1 drink a week and NHANES many, so compare the share at 1+ a week | open |
| 1.9 | Default treatments do not act on risk factors | a statin does not lower LDL, BP medication does not lower SBP or DBP | open |
| 1.10 | Smoking is fixed for life | after 18 years 25% current smokers vs 16%; former 20% vs 29% | planned. Smoking is a static risk factor, there is no quitting model |
| 1.11 | Education is fixed for life | less than high school 25% vs 12%; college graduates 23% vs 32% | planned. See below |
| 1.12 | New AFib cases at ages 80+ are about twice GBD 2019 | men about 1,350-1,500 vs 750 per 100,000 a year, women 1,100-1,180 vs 645; within about 25% up to age 79 | open. See below |

**1.11 Education.** Two causes are confirmed: the young had not finished school in 1999, and ages 18-19
are all coded "less than high school" in the NHANES file (`microsim_inputs/nhanes/derive.py`, `assign_kids_values`) and
keep that for life. One part is not explained: people aged 38-47 in 1999 have 16% in category 2
against 7% for the same birth years in 2017.

**1.12 AFib incidence.** Check: `Validation.afib_incidence`, printed by `nhanes_over_time`. In the
cohorts new AFib keeps rising with age in every study; in GBD it falls after 75-79. GBD incidence is
modelled from prevalence and mortality, not measured, so which is right above 80 is not settled.
The yearly model sees only AFib recorded at visits. A model on years at risk with all dated events
was tried (2026-12-10) and set aside: it gave two to five times GBD above age 70 and a simulated
prevalence of 36% at 80+, probably because simulated deaths do not depend on AFib (not checked).
Options not decided: a second incidence source for 80+, or making mortality depend on AFib.
The baseline AFib model is not part of this issue: in NHANES 2017 as created it is within about 1.5
points of GBD by age and gender (`Validation.afib_prevalence_at_baseline`, printed by `nhanes_baseline_pop`).

## 2. Outcomes

| # | Issue | Evidence | Where | Status |
|---|---|---|---|---|
| 2.1 | Starting models for cardiovascular disease and stroke are fit to old figures | `CVPrevalenceModel`, `StrokePrevalenceModel` and `DEFAULT_PREVALENCE_RISK_SCALING` hold fits to GBD 1999 figures that are no longer in the repository; the reference is now GBD 2019 (`reference/gbd.py`) | `calibration.py` has the fit functions; three tests in `test_calibration.py` are skipped until the refit | planned |
| 2.2 | Simulated event rates are above Burke 2024 | mortality about 1,070 vs 729 per 100,000 a year; MI in white people also high (table printed by `nhanes_over_time`) | outcome models | planned (refit of the outcome models) |
| 2.3 | QALYs ignore events before the simulation | a person who enters with a prior stroke, MI or dementia gets no quality-of-life reduction until a new event, so QALY totals are too high | `outcomes/qaly_assignment_strategy.py`, `get_conditions_for_person` | needs a decision: which reduction a prior event gets (it has no age, and the reduction is looked up by years since the event) |
| 2.4 | Non-cardiovascular death, brain scan term | the silent infarct branch scales the whole term including the 0.35 intercept, the white matter branch scales only its own part; the result depends on the order when a person has both | `outcomes/non_cv_death_model.py`, `get_scd_term` | needs a decision: fine if the scaling factors were optimized under exactly this arithmetic |
| 2.5 | ASCVD brain scan scaling factors need a re-check | the factors 2.6, 3.8 and 1.8 were optimized against published 4-year stroke rates while the white matter severity branches did not run (fixed since) | `outcomes/ascvd_outcome_model.py` | open (a validation run) |
| 2.6 | Dementia recalibration multipliers may need a refit | the multipliers 0.5 and 0.175 were set before later changes to the dementia model inputs | `outcomes/dementia_model.py` | open |

## 3. Cognition

Measured 2026-12-07 on 40,000 NHANES 1999 adults advanced 18 years, before the latest risk factor models.

| # | Issue | Evidence | Where | Status |
|---|---|---|---|---|
| 3.1 | The cognitive impairment flag is mostly noise | flagged: 32% at year 1, 45% at year 5, 76% at year 17 (dementia: 3.4% at year 17). The cutoff is a drop of 5.15 points from the first value, and a person's year-to-year change has SD 9.9. The same noise reaches the dementia model through the cognition slope | `Person.has_cognitive_impairment`, `outcomes/ci_model.py` | needs a decision on the definition |
| 3.2 | The mild cognitive impairment constants are out of date | the four `GCP_MEAN_*` constants were fit on an earlier simulated population; the share below the cutoff starts at 10.3% and drifts to 7.2% (a stable rule would sit near 6.7%). This also affects the "noMCI" person filter | `outcomes/cognition_outcome.py` | open. Refit whenever the risk factor or cognition models change |
| 3.3 | The MCI outcome never occurs at the default risk scaling | the gate `uniform() > riskScaling ** (1/4)` is never true at 1.0, so 0% every year. Possibly intended: for MCI, risk scaling may mean the target share free of MCI over 4 years, the opposite of its meaning for every other outcome | `outcomes/mci_model.py` | needs a decision: confirm the intended meaning, then fix or document. Also there: MCI is forced off when a `wmd*MedsAdded` key exists with value 0 |

## 4. Populations drawn from distributions (`distributions=True`)

| # | Issue | Evidence | Status |
|---|---|---|---|
| 4.1 | Drawn populations start slightly high | about +0.6 to +0.8 on BMI, waist, DBP and SBP at baseline; over 18 years MI was about 334 vs 282 per 100,000 for `distributions=False` (measured 2026-08, not re-measured) | open. Use drawn populations to compare scenarios, not for absolute event rates |
| 4.2 | Tails are too heavy | NHANES 2017, 40,000 people: A1c at 6.5+ 18.6% vs 9.8%, creatinine at 1.3+ 9.9% vs 3.8%, so diabetes and kidney disease found in year 1 roughly double (measured 2026-10) | open |

Likely causes: the correction cells leave out race and education, and `draw_within_bounds`
(`population/population_factory.py`) rejects below 0.9 x the minimum but allows up to 1.1 x the maximum.

## 5. Cohort data behind the risk factor models

The cohort files are private; only grouped summaries appear here. The corrections that are applied are
listed in `microsim_inputs/cohort/claude.md`, each with its check (`Validation.cohort_data`).

| # | Issue | Evidence | Status |
|---|---|---|---|
| 5.1 | NOMAS medication follow-up is dropped | `corrections.drop_rows_without_measurements` drops visits with no measured risk factor; medication is not among those. NOMAS loses about 88% of its rows, and with them about 37,000 visit pairs each for the statin and the BP medication models (32 and 37 pairs remain) | open. Not checked: whether those medication answers change over time or are carried forward; whether CHS and FOS have the same pattern |
| 5.2 | Random-zero BP correction is a flat 20 mmHg | ARIC and CARDIA early readings include the device's random zero. `RZ_OFFSET = 20` is the mean zero, derived from the data; no publication gives it. After it CARDIA sits about 4-6 mmHg below its later exams | open. Exact fix: subtract each reading's own zero, which needs the study files from BioLINCC or dbGaP |
| 5.3 | Physical activity is defined by each study's instrument | share "active" ranges from 57% to 98% by study | deliberate for now. The model is exported at ARIC's level |
| 5.4 | Waist is measured at different sites | CARDIA at the minimal girth, ARIC and MESA at the umbilicus, NHANES at the iliac crest; FOS and NOMAS have no waist (fully imputed) | open. Not corrected; the fit gives each study its own level and exports the average |
| 5.5 | CHS A1c reads about 0.5 high | one baseline substudy with an older method; 31% of its non-diabetics are at 6.5+ | deliberate (2026-11-26). It raises imputed A1c after age 65 |
| 5.6 | Creatinine, what remains after the corrections | CHS men go from 1.08 to 1.21 between visits 5 and 9 (3 years; visit 9 is not corrected), about four times the rise in ARIC and MESA; NOMAS about 0.1 above MESA at the same age and sex | open |
| 5.7 | NOMAS blood pressure is 10-17 mmHg above the other studies | matches the published NOMAS values, so it is the study, not the pooling. NOMAS is 1.3% of the BP pairs | deliberate |
| 5.8 | AFib is found at different rates by study | at ages 80+, visits with AFib range from 7.5% (MESA) to 21.3% (FOS) | open. Not corrected; the fit gives each study its own level and exports the average. See 1.12 |
| 5.9 | Fasting glucose has steps between exams | CARDIA about +10 between two exams, ARIC and FOS smaller | open. Glucose is used only in the imputation |

Checked 2026-12-12 against `microsim_inputs/cohort/corrections.py` and the checks report: no correction removes any of
these. What limits 5.3, 5.4, 5.7 and 5.8 is that every fit has a study term, so a study's level does
not distort the yearly change, only the exported level.

## 6. Not yet built

| # | What | Status |
|---|---|---|
| 6.1 | Checks of the NHANES dataframe (`data/fullyImputedDataset.dta`) against published US figures, in `validation.py`. An alcohol variable was miscoded for years without anything noticing | planned |
| 6.2 | A logic review of `treatment_strategies/` | open. One bug was found and fixed in 2026-08; the rest was not reviewed |

## 7. Looks like a bug, is not

| # | What | Why it is left |
|---|---|---|
| 7.1 | `ConvergenceWarning` from lifelines and "optimization failed to converge" from statsmodels during the trial tests | the trial fixtures have 50 people and 2 years, about 5 deaths: too few for a stable fit. The tests only check that a trial completes |
| 7.2 | Two equal intercepts in `risk_factors/alcohol_model.py` (`xb - 3.1956` twice) | the fitting data had no one at 1-6 drinks a week, so that category is given probability 0 on purpose |
| 7.3 | On/off risk factor models are probit, not logistic | chosen because it needed no change to microsim's code; confirmed 2026-12-11 |

## Decisions that shape the above

These were made on purpose; an entry above is not a request to change them.
- The risk factor models are fit on the cohorts only. NHANES is used only to check them.
- No calendar time in the models, and no adjustment of their level to NHANES.
- No age-by-sex terms in the lipid models (1.4).
- The on/off models stay probit (7.3).
- People do not enter a simulated population, so prevalence is checked only when a population is created.
