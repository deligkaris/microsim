# Regression Models Package Documentation

Reusable statistical model building blocks — coefficient containers and person-to-prediction bridge classes — shared by both `risk_factors/` and `outcomes/`.

## Overview

The `regression_models/` package provides two complementary layers:

1. **Data containers** (`RegressionModel`, `CoxRegressionModel`): passive holders of regression coefficients, standard errors, and residual/hazard parameters loaded from `data/*ModelSpec.json` files.
2. **Bridge classes** (`LinearRiskFactorModel` and its subclasses): wrap a container and an input table (`model_inputs.py`), and compute the next risk-factor value or outcome probability.

These classes are **generic** — they are not specific to risk factors or outcomes. The same `LinearRiskFactorModel` is instantiated both by `RiskModelRepository` to advance a blood-pressure trajectory and by outcome model repositories to compute stroke probability. For how each domain wires them up, see `../risk_factors/claude.md` and `../outcomes/claude.md`.

## Directory Structure

- `__init__.py`: Re-exports all public classes (`RegressionModel`, `CoxRegressionModel`, `LinearRiskFactorModel`, `LogisticRiskFactorModel`, `RandInterceptLogisticRiskFactorModel`, `CoxRiskFactorModel`, `RelativeRiskFactorModel`, `LinearProbabilityRiskFactorModel`, `RoundedLinearRiskFactorModel`, `TwoPartCountRiskFactorModel`, `TwoPartAmountRiskFactorModel`). Import from `microsim.regression_models` rather than individual module paths.
- `regression_model.py`: Base coefficient container (`RegressionModel`).
- `cox_regression_model.py`: Cox-specific coefficient container (`CoxRegressionModel`); subclass of `RegressionModel`.
- `linear_risk_factor_model.py`: Core bridge class (`LinearRiskFactorModel`); all other bridge classes inherit from it.
- `logistic_risk_factor_model.py`: Binary-outcome bridge (`LogisticRiskFactorModel`); applies inverse logit to the linear predictor.
- `rand_intercept_logistic_risk_factor_model.py`: Logistic bridge with a per-person random intercept (`RandInterceptLogisticRiskFactorModel`); used for longitudinal binary outcomes.
- `cox_risk_factor_model.py`: Cox proportional-hazards bridge (`CoxRiskFactorModel`); converts the linear predictor and baseline cumulative hazard into an annual event probability.
- `relative_risk_factor_model.py`: Relative-risk bridge (`RelativeRiskFactorModel`); exponentiates the linear predictor; designed for use in multinomial logistic regression (note: relative risks are not odds ratios).
- `linear_probability_risk_factor_model.py`: Linear-probability bridge (`LinearProbabilityRiskFactorModel`); adds a residual draw then thresholds at 0.5 to return a boolean.
- `rounded_linear_risk_factor_model.py`: Rounded-linear bridge (`RoundedLinearRiskFactorModel`); adds a residual draw then rounds to the nearest non-negative integer; used for count-like risk factors (e.g., medication counts).
- `two_part_count_risk_factor_model.py`: Two-part count (`TwoPartCountRiskFactorModel`); an on/off spec, then for people who are on, 1 + a rounded count; used for the BP medication count.
- `two_part_amount_risk_factor_model.py`: Two-part amount (`TwoPartAmountRiskFactorModel`); an on/off spec, then for people who are on, an amount on the log scale, never below a minimum; used for alcohol.
- `model_inputs.py`: Helpers for input tables, which map each coefficient name to a function computing that input from a `Person`.

## Coefficient Containers

### `RegressionModel`

Passive data container for standard regression models.

```python
RegressionModel(
    coefficients,  # dict: {str: float}
    coefficient_standard_errors,  # dict: {str: float}
    residual_mean,  # float
    residual_standard_deviation,  # float
)
```

**Key methods:**
- `to_json()`: Serialize to JSON string (keys: `coefficients`, `coefficient_standard_errors`, `residual_mean`, `residual_standard_deviation`).
- `write_json(filepath)`: Write JSON to file.

Instances are constructed by repositories from the `data/*ModelSpec.json` specification files and passed directly to bridge-class constructors.

### `CoxRegressionModel`

Subclass of `RegressionModel` for Cox proportional-hazards models. Stores the same four fields, but `residual_mean` is interpreted as `_one_year_linear_cumulative_hazard` and `residual_standard_deviation` as `_one_year_quad_cumulative_hazard` (coefficients of the linear and quadratic terms of the baseline cumulative hazard approximation). The JSON serialization reuses the base `residual_mean`/`residual_standard_deviation` keys for compatibility.

## Bridge Classes

All bridge classes inherit from `LinearRiskFactorModel`. The hierarchy is:

```
LinearRiskFactorModel
  ├── CoxRiskFactorModel
  ├── LogisticRiskFactorModel
  │     └── RandInterceptLogisticRiskFactorModel
  ├── RelativeRiskFactorModel
  ├── LinearProbabilityRiskFactorModel
  └── RoundedLinearRiskFactorModel
```

### `LinearRiskFactorModel`

The core bridge. Wraps a `RegressionModel` and an input table, computes the linear predictor (intercept + sum of coefficient × input), and optionally exponentiates it (`log_transform=True`). Construction fails if a coefficient has no input.

**Constructor:**
```python
LinearRiskFactorModel(
    regression_model, inputs, log_transform=False, draw_residual=False, log_shift=0.0
)
```

`log_shift` is for a log model of `value - log_shift` (A1c: `log(A1c - 4)`): the estimate is
`exp(linear predictor) + log_shift`.

`draw_residual=True` adds a residual draw (from `person._rng`) to every estimate. The cohort risk factor
specs are one-year steps whose residual SD is the year-to-year noise, so `RiskModelRepository` builds
them with it on.

**Key methods:**
- `estimate_next_risk(person, rng=None, withResidual=False)`: Returns the linear predictor, plus a residual draw from `N(residual_mean, residual_std)` when `withResidual=True` or the model was built with `draw_residual=True`, exponentiated if `log_transform=True`. The residual is on the model's scale: log models add it before exponentiating.
- `get_risk_for_person(person, rng, years)`: Thin wrapper around `estimate_next_risk`; provided for interface consistency with bridge subclasses.
- `draw_from_residual_distribution(rng)`: Draws one sample from `N(residual_mean, residual_standard_deviation)` using the supplied RNG.
- `get_intercept()`: Returns `parameters["Intercept"]`; overridden by `CoxRiskFactorModel` to return `0`.

Interaction terms (e.g. `"lagAge#lagSbp"`) are ordinary entries in the input table that compute the product.

### `CoxRiskFactorModel`

Wraps a `CoxRegressionModel`. Computes event probability for a one-year interval using the Cox model formula:

```
P(event in year t) = H₀(t-1, t) × exp(linear_predictor)
```

where the baseline cumulative hazard `H₀` is approximated as a quadratic polynomial in years-in-simulation.

**Key methods beyond the base:**
- `linear_predictor(person)`: Returns the raw linear predictor (no intercept).
- `get_cumulative_hazard_for_interval(intervalStart, intervalEnd)`: Baseline cumulative hazard between two time points.
- `get_cumulative_hazard_for_years_in_sim(yearsInSim)`: Convenience wrapper for the interval `[yearsInSim-1, yearsInSim]`.
- `get_risk_for_person(person, years)`: Returns the annual event probability used by outcome model repositories.

### `LogisticRiskFactorModel`

Applies the inverse logit (sigmoid) to the linear predictor to produce a probability in `[0, 1]`. Clamps near 0 for linear predictors below −10 and near 1 above +10 to avoid overflow.

**Key methods:**
- `estimate_linear_predictor(person)`: Returns the raw linear predictor.
- `logit(linearRisk)`: Applies the numerically-stable sigmoid.
- `estimate_next_risk(person)`: Returns `logit(linear_predictor)`.

Used for binary risk factor transitions (e.g., atrial fibrillation onset) and binary outcome probabilities.

### `RandInterceptLogisticRiskFactorModel`

Extends `LogisticRiskFactorModel` with a person-specific random intercept stored in `person._randomEffects[rand_intercept_name]`. The random-intercept standard deviation and mean are read from the `RegressionModel`'s `residual_standard_deviation` and `residual_mean` fields.

**Constructor:**
```python
RandInterceptLogisticRiskFactorModel(
    regression_model,
    inputs,
    log_transform=False,
    rand_intercept_name=None,  # key into person._randomEffects
)
```

**Key methods:**
- `estimate_next_risk(person)`: Adds the person's stored random intercept to the linear predictor before applying the sigmoid.

Used for outcome models (e.g., dementia) where individuals have persistent unobserved heterogeneity.

### `RelativeRiskFactorModel`

Exponentiates the linear predictor to produce a relative risk (not an odds ratio). Designed for use in multinomial logistic regression implementations.

**Key method:**
- `estimate_rel_risk(person)`: Returns `exp(linear_predictor)`.

### `LinearProbabilityRiskFactorModel`

Linear probability model: computes the linear predictor, adds a residual draw from the model's residual distribution (using `person._rng`), then thresholds at 0.5 to return a boolean.

**Key method:**
- `estimate_next_risk(person)`: Returns `True` if `linear_predictor + residual > 0.5`, else `False`.

### `RoundedLinearRiskFactorModel`

Linear model for non-negative integer outcomes: computes the linear predictor, adds a residual draw, rounds to the nearest integer, and clamps to `0` if negative.

**Key method:**
- `estimate_next_risk(person)`: Returns `max(0, round(linear_predictor + residual))`.

Used for count-like risk factors.

### `TwoPartCountRiskFactorModel`

Not a subclass: holds a `LinearProbabilityRiskFactorModel` (on/off) and a `RoundedLinearRiskFactorModel` (further units).

**Key method:**
- `estimate_next_risk(person)`: Returns `0` when off, else `1 + further units`. Stopping and starting happen only through the on/off spec.

Used for the antihypertensive medication count.

### `TwoPartAmountRiskFactorModel`

Holds a `LinearProbabilityRiskFactorModel` (on/off) and a log-scale `LinearRiskFactorModel` with yearly noise (the amount).

**Key method:**
- `estimate_next_risk(person)`: Returns `0` when off, else `max(amount, minimum)`.

Used for alcohol (drinks per week; minimum 1, the regular-drinker threshold).

## model_inputs.py

Every bridge model is built with an **input table**: a dict mapping each non-intercept coefficient
name to a function that computes that input from a `Person`. The model's linear predictor is the
intercept plus the sum of coefficient × input. Nothing is inferred from the coefficient name, so a
spec term means exactly what its table entry says, and a coefficient with no entry raises
`ValueError` when the model is built.

`model_inputs.py` holds the small helpers the tables use:

| Helper | Input it builds |
|---|---|
| `attr(name)` | a scalar attribute or property as is, `person._<name>` (e.g. `gender`, `black`) |
| `last(name)` | latest value of a history attribute, `person._<name>[-1]` |
| `log_last(name)` | `log(person._<name>[-1])` |
| `mean(name)` | mean of a history attribute over all waves so far (the notebook's `pastMean`) |
| `mean_log(name)` | mean of the logs of a history attribute |
| `indicator(name, value)` | `1` if a static attribute equals `value`, else `0` (the spec's `name[T.value]` term) |
| `race(person)` | race as the specs see it: Asian maps to white (NHANES has no Asian category) |
| `race_indicator(value)` | `1` if `race(person) == value`, else `0` (the spec's `raceEthnicity[T.value]` term) |
| `product(*inputs)` | product of other inputs (the spec's `a#b` interaction term) |

**No lambdas in tables.** Parallel runs pickle the models to send them to worker processes, and
lambdas cannot be pickled. Use the helpers above, or a named module-level function for a one-off
input (e.g. `_square_age` in `outcomes/non_cv_death_model.py`).

Where the tables live:
- `risk_factors/cohort_inputs.py`: `COHORT_INPUTS`, shared by the cohort risk factor and treatment
  specs and the AFib incidence model (`lag<X>`, `meanLag<X>`, `logLag<X>`, age categories,
  demographic and indicator terms).
- `_INPUTS` next to each other model: AFib prevalence (`risk_factors/afib_model.py`), non-CV death,
  stroke partition, CV/ASCVD (interaction products such as `lagAge#lagSbp#black` and the
  cholesterol/HDL ratios), and the stroke NIHSS/subtype models (alcohol category).

Example:
```python
from microsim.regression_models.model_inputs import last, product, race_indicator


def _square_age(person):
    return person._age[-1] ** 2


_INPUTS = {
    "age": last("age"),
    "squareAge": _square_age,
    "lagAge#lagSbp": product(last("age"), last("sbp")),
    "raceEthnicity[T.4]": race_indicator(4),
}
model = LogisticRiskFactorModel(load_regression_model("someModel"), _INPUTS)
```

## Integration with JSON Model Specifications

Model specifications are stored in `data/*CohortModelSpec.json`. Each spec file contains a `coefficients` dict; every key except `Intercept` must have an entry in the input table the model is built with. The JSON is loaded by repositories (`CohortRiskModelRepository` in `risk_factors/`, outcome model repositories in `outcomes/`) to construct `RegressionModel` instances, which are then wrapped in the appropriate bridge class.

The mapping is:

```
data/*CohortModelSpec.json
  ↓ loaded by
CohortRiskModelRepository / OutcomeModelRepository
  ↓ constructs
RegressionModel (or CoxRegressionModel)
  ↓ wrapped, with an input table, by
LinearRiskFactorModel (or subclass)
  ↓ called per-person in
RiskModelRepository.advance_person() / OutcomeModelRepository.get_outcome_for_person()
```

For details on how risk-factor repositories wire these models, see `../risk_factors/claude.md`. For outcome model wiring, see `../outcomes/claude.md`.

## Cross-References

- **Main architecture**: `../../CLAUDE.md`
- **Risk factor models**: `../risk_factors/claude.md` — how bridge classes are instantiated and called during risk factor advancement
- **Outcome models**: `../outcomes/claude.md` — how bridge classes are used to compute outcome probabilities
- **Person class**: `../person/person.py` — source of attribute values (`_age`, `_sbp`, `_randomEffects`, `_rng`, etc.) consumed by bridge classes
- **Model spec files**: `../data/*CohortModelSpec.json` — JSON coefficient sources for both NHANES and Kaiser cohorts
