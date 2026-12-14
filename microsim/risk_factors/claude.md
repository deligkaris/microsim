# Risk Factors Module Documentation

This document provides detailed guidance for working with risk factors in the MICROSIM framework. For general architecture and project overview, see `../../CLAUDE.md`.

## Overview

The risk_factors module manages both static (demographic) and dynamic (time-varying) risk factors that drive individual health trajectories in the microsimulation. The yearly risk factor models are fit on pooled cohort data (`microsim_inputs/cohort/`); NHANES and Kaiser Permanente data supply the people a simulation starts with.

**Key concepts:**
- **Static risk factors**: Demographics that don't change over time (race, education, gender, smoking status, modality)
- **Dynamic risk factors**: Time-varying physiological and behavioral factors (age, blood pressure, cholesterol, BMI, etc.)
- **Risk models**: Statistical models (linear, logistic, probit) that predict how risk factors evolve over time

## Risk Factor Types

### Static Risk Factors

Static risk factors are set at Person initialization and remain constant throughout the simulation.

**Available static risk factors:**
- `gender`: Male/Female (see `gender.py`)
- `raceEthnicity`: Racial/ethnic categories (see `race_ethnicity.py`)
- `education`: Educational attainment levels (see `education.py`, `education_model.py`)
- `smokingStatus`: Smoking status categories (see `smoking_status.py`)
- `modality`: MRI modality indicator for neuroimaging studies (see `modality.py`, `modality_model.py`)

### Dynamic Risk Factors

Dynamic risk factors evolve over time according to statistical models and are updated at each simulation wave.

**Available dynamic risk factors:**
- **Age**: `age` (see `age_model.py`)
- **Blood pressure**: `sbp` (systolic), `dbp` (diastolic)
- **Metabolic**: `a1c` (glycated hemoglobin), `bmi` (body mass index)
- **Lipids**: `hdl`, `ldl`, `trig` (triglycerides), `totChol` (total cholesterol)
- **Cardiovascular**: `afib` (atrial fibrillation, see `afib_model.py`), `pvd` (peripheral vascular disease, see `pvd_model.py`)
- **Behavioral**: `anyPhysicalActivity`, `alcoholDrinksPerWeek` (yearly model: the two alcohol specs in the table below; baseline for people without a value: `alcohol_model.py`; categories used by outcome models: `alcohol_category.py`)
- **Anthropometric**: `waist` (waist circumference, see `waist_model.py`)
- **Renal**: `creatinine`

### Risk Factor Categories

Risk factors are categorized as either:
- **Categorical**: Discrete categories (e.g., gender, race, education, smoking status)
- **Continuous**: Numeric values (e.g., age, blood pressure, cholesterol, BMI)

This distinction affects how they are modeled and used in outcome predictions. See `risk_factor.py` for the full enumeration and category definitions (`CategoricalRiskFactorsType`, `ContinuousRiskFactorsType`).

## Model Implementations

### Model Types

The framework supports multiple statistical model types for risk factor prediction:

1. **Linear Models**: `LinearRiskFactorModel`
   - For continuous outcomes with normal distributions
   - Used for: Blood pressure, cholesterol, BMI, etc.

2. **Logistic Models**: `LogisticRiskFactorModel`
   - For binary outcomes
   - Used for: AFib at baseline (`afib_model.py`)

3. **Probit Models**: `ProbitRiskFactorModel`
   - Yearly on/off models: on when the score plus standard normal noise is above 0.5
   - Used for: statin, physical activity, AFib (yearly), and the on/off parts of BP medication and alcohol

`LinearRiskFactorModel`, `LogisticRiskFactorModel` and `ProbitRiskFactorModel` are in `microsim/regression_models/`.

### Model Specification Files

Risk factor model parameters (regression coefficients, intercepts, variance) are stored in JSON files:
- Location: `data/*CohortModelSpec.json`
- Contains: Regression coefficients and model parameters for various risk factors (LDL, BMI, A1C, etc.)
- One set of specs, used for every population type

These JSON specifications are loaded by the model repositories and used to parameterize the statistical models.

The cohort specs are fit by `microsim_inputs/cohort/` (`poetry run build-cohort-models --data <folder>`, private
data), see `microsim_inputs/cohort/claude.md`.

**Cohort specs are one-year steps**, fit on the pooled cohorts only (NHANES is used only to validate;
no calendar time, no level adjustment to NHANES). Base form:
`next year = own last value + own history mean + age + gender + race + smoking + noise`. The residual
SD is the year-to-year noise, drawn every year (`draw_residual=True` in
`RiskModelRepository._initialize_linear_risk_model`; on the model's scale for log models).

| Model | Scale | Differences from the base form |
|---|---|---|
| SBP, DBP | log | age in 6 categories, each also by gender |
| HDL | log | no age term |
| Triglycerides | log | fit on visit pairs 5+ years apart |
| LDL | plain | fit on visit pairs 5+ years apart |
| Creatinine | log | |
| Total cholesterol, BMI, waist | plain | |
| A1c | log(A1c - 4) | no history mean; age in 5 categories; `diabetes` term (A1c ever 6.5+) |
| Physical activity | on/off | exported at ARIC's level |
| Statin | on/off | pairs starting 2000 or later; age in 6 categories |
| BP medication | two specs | pairs starting 2000 or later, last SBP and DBP in both: `anyAntiHypertensive` (on/off, age categories) and `antiHypertensiveExtra` (treated people take 1 + a rounded count) |
| Alcohol | two specs | `anyAlcohol`: regular drinker (1+ drinks a week), on/off; `alcoholAmount`: the amount for regular drinkers, log scale, never below 1. Its last value is the amount the last time the person was a regular drinker, with a `newDrinker` term for first-time drinkers. A person who is not a regular drinker is recorded as 0 |
| AFib | on/off, permanent | for people without AFib, the yearly chance of developing it; no own history mean; age as a line whose slope changes at 75, each age term also by gender. Sees only AFib recorded at visits, see `microsim_inputs/cohort/claude.md` |

**Equations.** `y` is the risk factor on the model's scale (the value, its log, or `log(A1c - 4)`).

1. One year: `y(t+1) = rho * y(t) + (1 - rho) * target(t) + noise`, noise normal with SD `sigma`.
   `rho` is the share of a person's distance from their target that remains after one year.
2. The target is the value the person is pulled toward:
   `target = b0 + bMean * (own history mean) + age term + bGender * gender + race term + smoking term`
   (terms differ by model, see the table). It changes every year with age and the history mean.
3. What the spec file holds: the coefficient on the own last value is `rho`; every other coefficient
   is its target coefficient multiplied by `(1 - rho)`; the residual SD is `sigma`. So microsim only
   sums coefficient x input and adds a noise draw.
4. Fit, over a gap of n years between two visits (n yearly steps in a row):
   `y(t+n) = rho^n * y(t) + (1 - rho^n) * target + accumulated noise`.
   One `rho` is fit to all visit pairs, each with its own n. Age advances year by year inside the
   target; the other terms are held at the first visit. The residual variance by gap is fit as
   `A * (1 - rho^(2n)) + B`, and the one-year SD is `sigma = sqrt(A * (1 - rho^2) + B)`.
5. On/off models (probit): `P(on next year) = Phi(a + b * (on this year))`, with `a` the sum of the
   other terms and `Phi` the standard normal distribution function. Over a gap, with `p(0)` the
   observed state (0 or 1): `p(k) = p(k-1) * Phi(a(k) + b) + (1 - p(k-1)) * Phi(a(k))`, and `p(n)` is
   compared with the state at the second visit. The spec stores the intercept + 0.5 and SD 1;
   microsim turns the person on when `score + N(0, 1) > 0.5`.

Example, BMI: `rho` = 0.947, so 85% of the distance from the target remains after 3 years and 58%
after 10; the history mean has weight 0.92 in the target (0.049 in the spec, after `(1 - rho)`).
The alcohol amount uses form 1 to 4; the count of further BP drugs is chained over the gap like 5,
on microsim's rounding rule.

## Key Files in This Module

- `risk_factor.py`: Core enumerations (DynamicRiskFactorsType, StaticRiskFactorsType, CategoricalRiskFactorsType, ContinuousRiskFactorsType)
- `risk_model_repository.py`: Base `RiskModelRepository` with bounds enforcement and model initialization helpers
- `risk_factor_bounds.py`: `RiskFactorBounds`, the lowest and highest value each dynamic risk factor may take (adults and children)
- `cohort_risk_model_repository.py`: `CohortDynamicRiskFactorModelRepository`, which registers one model per dynamic risk factor, and `CohortStaticRiskFactorModelRepository`
- `cohort_inputs.py`: `COHORT_INPUTS`, the table mapping every coefficient name of the cohort specs to a function of the Person
- `initialization_model_repository.py`: `InitializationModelRepository` — seeds PVD, AFIB, WAIST, EDUCATION, ALCOHOL, MODALITY at Person construction
- Individual model files:
  - `age_model.py`: Age progression
  - `afib_model.py`: Atrial fibrillation at baseline: a logistic model fit on the cohort visits (age, gender, race, smoking, on BP medication) with its intercept shifted to the GBD level; derivation in `microsim_inputs/cohort/claude.md`. The yearly model is the AFib cohort spec
  - `pvd_model.py`: Peripheral vascular disease
  - `waist_model.py`: Waist circumference
  - `alcohol_model.py`: Alcohol consumption at baseline (initialization; the yearly model is the two alcohol cohort specs)
  - `education_model.py`: Education (initialization)
  - `modality_model.py`: MRI modality (initialization)
  - `a1c.py`: Utility functions to convert between fasting glucose and A1C (`convert_fasting_glucose_to_a1c`, `convert_a1c_to_fasting_glucose`)
  - `gfr_equation.py`: `GFREquation` — CKD-EPI glomerular filtration rate calculation
- Demographic enums:
  - `gender.py`: Gender categories
  - `race_ethnicity.py`: Race/ethnicity categories
  - `smoking_status.py`: Smoking status categories
  - `education.py`: Education level categories
  - `alcohol_category.py`: Alcohol consumption categories

## Integration with Person Class

Every risk factor is an attribute of the Person, named after its enum value with an underscore in front:

```python
# In person/person.py
person._gender            # static: one value
person._sbp               # dynamic: a list with one value per wave, person._sbp[-1] is the latest

person._staticRiskFactors    # list of the static risk factor names, eg ["raceEthnicity", "gender", ...]
person._dynamicRiskFactors   # list of the dynamic risk factor names, eg ["age", "sbp", ...]
```

The values a Person starts with come from the population data (`person/person_factory.py`); risk
factors that data does not hold are seeded by `InitializationModelRepository`. When a Person is
advanced, each dynamic risk factor gets a new value from its model in the dynamic repository
(accessed via `PopulationRepositoryType.DYNAMIC_RISK_FACTORS`), kept within `RiskFactorBounds`.

## Repository Pattern

Risk factors follow the Repository Pattern:

```
RiskModelRepository (risk_model_repository.py)  ← base class
  ↓ subclassed by
CohortDynamicRiskFactorModelRepository (cohort_risk_model_repository.py)
  ↓ loads from
data/*CohortModelSpec.json (via load_regression_model)
```

Repositories are accessed through the Population's `PopulationRepositoryType.DYNAMIC_RISK_FACTORS` or `PopulationRepositoryType.STATIC_RISK_FACTORS` enum.

## Modifying Risk Factor Models

### Updating Model Parameters

- **Cohort models:** the spec files are generated, not edited by hand. Change the fit in
  `microsim_inputs/cohort/` (`models.py` holds the choices per model), rebuild and install the specs
  (`poetry run build-cohort-models --data <folder> --install`); see `microsim_inputs/cohort/claude.md`.
- **How a spec is applied** (log scale, noise, on/off rule): the model classes in
  `microsim/regression_models/` and the helpers in `risk_model_repository.py`.
- **Which model a risk factor uses:** `CohortDynamicRiskFactorModelRepository` in
  `cohort_risk_model_repository.py`.
- **A new term in a spec** needs an entry in `COHORT_INPUTS` (`cohort_inputs.py`); a coefficient with
  no input fails when the model is built.

### Adding a New Risk Factor

To add a completely new risk factor:

1. Add enum entry to `risk_factor.py` (either `DynamicRiskFactorsType` or `StaticRiskFactorsType`)
2. Create model file if needed (e.g., `new_risk_factor_model.py`)
3. Add model specification to `data/*CohortModelSpec.json` if using statistical model
4. Register the model in `cohort_risk_model_repository.py` (or `initialization_model_repository.py` for a starting value)
5. Give it a starting value in `person/person_factory.py` and bounds in `risk_factor_bounds.py`
6. Add it to the input table of every model that uses it (`cohort_inputs.py` for cohort specs, `_INPUTS` in each outcome model file)

## Common Tasks

### Accessing Risk Factors from a Person

```python
# Static risk factors
gender = person._gender
race = person._raceEthnicity

# Dynamic risk factors: one value per wave
sbpNow = person._sbp[-1]
ageAtStart = person._age[0]

# or by name
sbpNow = getattr(person, "_" + DynamicRiskFactorsType.SBP.value)[-1]
```

### Using Risk Factors in Outcome Models

Each model has an input table mapping its coefficient names to functions of the Person (helpers in `../regression_models/model_inputs.py`). Cohort specs share `COHORT_INPUTS` in `cohort_inputs.py`; outcome models define `_INPUTS` next to their coefficients.

### Testing Risk Factor Models

Risk factor tests are in `test/test_risk_model_repository.py`, `test/test_linear_risk_factor_model.py`,
`test/test_risk_factor_advance_with_fixture_models.py` and related files. The fit functions of the cohort
models are tested in `microsim_inputs/test/`. Guidelines for tests that draw random numbers:
`test/claude.md`.

## Cross-References

- **Main architecture**: `../../CLAUDE.md`
- **Trial framework**: `../trials/claude.md`
- **Outcome models**: `../outcomes/` (outcomes depend on risk factors for predictions)
- **Treatment strategies**: `../treatment_strategies/` (treatments modify risk factors)
- **Person class**: `../person/person.py` (risk factor storage and evolution)
- **Model inputs**: `cohort_inputs.py` and `../regression_models/model_inputs.py` (risk factor usage in models)
