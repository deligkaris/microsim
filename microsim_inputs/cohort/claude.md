# Cohort Models Build

Fits the 18 cohort models microsim uses (`microsim/data/*CohortModelSpec.json`) from two files of pooled
cohort data: ARIC, CARDIA, CHS, FOS, MESA and NOMAS, one row per person and visit.

**The data is private.** `combinedCohort.dta` and `meds.dta` are never in the repo; the code reads
them from a folder given on the command line. Nothing from them may enter the repo: no file, no path,
no participant-level value. Tests use made-up tables. Checks return grouped summaries only.

## Run

```bash
poetry run build-cohort-models --data <folder>                     # writes microsim_inputs/cohort/built/
poetry run build-cohort-models --data <folder> --checks            # also the checks, see below
poetry run build-cohort-models --data <folder> --checks --all-checks   # also every check, raw next to corrected
poetry run build-cohort-models --data <folder> --checks-only raw   # only the checks of the untouched files
poetry run build-cohort-models --data <folder> --checks-only       # checks up to the corrected data, no fit
poetry run build-cohort-models --data <folder> --checks-only imputed   # every check, no fit
poetry run build-cohort-models --data <folder> --install           # also copies the specs to microsim/data
```

- `built/` (specs, and the check plots) is ignored by git.
- The imputation has a fixed seed (`impute.SEED`), so the same files give the same models.

## The steps

`build.build()` runs them in this order.

| Step | File | What it does |
|---|---|---|
| 1. Load | `load.py` | reads the two files, attaches the drugs recorded at each visit, makes the drug classes and the yes/no treatment answers agree |
| 2. Correct | `corrections.py` | one function per data issue; then the limits and the table with microsim's names |
| 3. Impute | `impute.py` | MICE, 20 cycles |
| 4. Prepare | `prepare.py` | measured-or-imputed flags, last value and history mean columns |
| 5. Fit | `fit.py`, `models.py`, `afib_prevalence.py` | the fit functions; the settings and fits of the 17 yearly models; the baseline AFib model |
| 6. Export | `build.py` | one spec file per model |

### 1. Load
- Drugs are matched to visits on person, days since the first visit and visit number.
- Untreated by the yes/no answer and no class recorded: 0 BP drugs. Says treated but no class
  recorded: unknown (imputed, then raised to at least 1).
- CARDIA's drug classes are incomplete: its statin comes from the yes/no cholesterol drug answer.

### 2. Correct
The reason and the sources of each correction are in the function's docstring.

| Issue | Function | Correction |
|---|---|---|
| BP instrument, ARIC and CARDIA | `correct_random_zero_aric_cardia` | 20 mmHg subtracted from all readings of the early years |
| BP instrument, CHS | `correct_chs_first_sbp` | SBP readings 1 and 2 of years 0-1 brought to the corrected average |
| FOS exam 9 | `fill_fos_exam9_sbp` | the visit average stands in for the missing SBP readings |
| BP averages | `recompute_bp_averages` | recomputed from the readings; DBP readings under 30 dropped |
| FOS gender map | `reverse_fos_gender` | male / female reversed |
| Creatinine, ARIC | `correct_aric_creatinine` | published recalibration by visit |
| Creatinine, FOS | `estimate_fos_creatinine_shifts`, `apply_fos_creatinine_shifts` | shifts for exams 2, 5, 7 estimated against CARDIA and MESA |
| Creatinine, CHS | `correct_chs_creatinine` | small shifts at visits 2 and 5 |
| Smoking status | `fill_smoking_status` | blanks filled from the person's other visits |
| Empty rows | `drop_rows_without_measurements` | rows with no measured risk factor dropped |
| Limits | `apply_limits_and_ages` | implausible values become missing; ages 18-110 kept |
| Alcohol units | `convert_alcohol_units` | ARIC grams and CARDIA mL converted to drinks per week |

### 3. Impute
- Study enters as dummies; triglycerides, glucose, A1c and creatinine on the log scale.
- A variable with fewer than 50 measured rows in a study gets no shift for that study.

### 5. Fit
- The yearly form and its equations: `microsim/risk_factors/claude.md`.
- Only pairs of visits where the risk factor was measured at both ends, 0.25 to 10 years apart,
  rounded to whole yearly steps.
- The study is a fixed effect, averaged out when the model is exported.
- `models.fit_models` holds the choices per model (scale, age categories, long gaps only, pairs from
  2000, the two-part BP medication and alcohol models).
- `fit.GENDER_AGE`, `fit.AGE_BANDS` and `fit.WITH_BP_TERMS` are module switches the fits set and reset.
- AFib: for people without it, the yearly chance of developing it. It is permanent, as in the cohorts
  (nobody is without it at a later visit): `fitOnsetChain` on the pairs starting without it
  (`models.afibPairs`), and the own last value gets `fit.STAYS_ON`. Age is a line whose slope changes at
  75, and each age term also enters times gender; with gender, race and smoking that is 11 terms.
- AFib, known limit: the model sees only AFib recorded at visits. The cohort file also has the time to each
  person's AFib event (`ttoafib`), and nearly half of those events fall after the last visit row. A fit
  on years at risk with all events gives about three times the rate at older ages; it was tried and not
  adopted: in a simulation prevalence ran to 36% at 80+ (probably because simulated deaths do not
  depend on AFib, not checked).

### Baseline AFib (`afib_prevalence.py`): who has AFib when a person is created
Every step of this derivation is code in the repository:

| Step | Where | What it does |
|---|---|---|
| 1. The visits | `afib_prevalence.prevalence_visits` | the visits of the prepared table with AFib recorded |
| 2. The fit | `afib_prevalence.fit_afib_prevalence`, `to_spec` | logistic regression; study averaged out; written as `afibPrevalenceCohortModelSpec.json` |
| 3. The level | `calibration.fit_afib_prevalence_shift` (`microsim/calibration.py`) | the shift of the intercept at which NHANES 2017 adults have the AFib share GBD prevalence implies for their age and gender mix |
| 4. In the simulation | `microsim/risk_factors/afib_model.py` | `AFibPrevalenceModel` = the spec + the shift (`_interceptShift`); `test_afib_prevalence_model` checks the shift equals step 3 |

- Form: age and age squared, each also times gender; gender; race; smoking; on BP medication. The reasons,
  including why SBP, BMI and DBP are left out, are in the module docstring.
- To change the form: edit `afib_prevalence._design`, rebuild and install the spec, rerun
  `fit_afib_prevalence_shift()` and put its result in `AFibPrevalenceModel._interceptShift`; a new term
  also needs an input in `afib_model.py` and in `calibration.afib_prevalence_linear_predictor`.
- The cohorts supply the pattern only: the shift (+0.44 on the logit scale, odds x 1.6) corrects their
  level, which is low because AFib is undercounted at visits.

## Checks

`--checks` tells the story of the data work in order, printed and saved as `built/checks/report.txt`
and, with the plots, as one page, `built/checks/report.html`; the commands that open the two are
printed at the end. `Validation.cohort_data(<folder>)` (`microsim/validation.py`) does the same and fits
nothing; it equals `--checks-only imputed`.

- One section per step: the data, each correction, AFib (what its model is fit on), the far-out values,
  the imputation and, after a fit, the yearly AFib model against the cohort pairs and the baseline AFib
  model against the visits.
- A section has the step's explanation (the first paragraph of the docstring of the function that makes
  the correction, so it is written once), then its check **before and after side by side**
  (`checks.side_by_side`), then what the step printed.
- `--all-checks` (`allChecks=True`) adds every check of the raw data next to the corrected data
  (`visit_table_checks`, `cohort_table_checks`).
- `--checks-only raw` prints the data overview and every check of the untouched files (seconds);
  `--checks-only` stops after the corrections; `--checks-only imputed` after the imputation.
- Every check in `checks.py` takes a table and returns a summary table (or saves a plot), never
  individual rows. `checks.Report` prints each part and writes the page.

## Tests

`microsim_inputs/test/test_cohort_build.py`: the fit functions recover known parameters from simulated yearly data
seen at mixed gaps; the join and each correction on a few made-up rows. No cohort data.
