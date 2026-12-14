# Reference Numbers

Figures from outside sources that a simulation result is compared with, or that a starting model is
fit to. Numbers only: nothing here simulates, compares or fits.

```python
from microsim.reference import GBD, Burke2024, Kantor2015, Rosinger2017, AFibPublished
```

| File | Class | Content |
|---|---|---|
| `gbd.py` | `GBD` | Global Burden of Disease figures for the USA in 2019, by sex and 5-year age group (15-19 to 95+): `GBD.prevalence` and `GBD.incidence` for cardiovascular diseases, stroke, ischemic heart disease, AFib, dementias, idiopathic epilepsy, Parkinson's disease, multiple sclerosis, motor neuron disease and headache disorders. One download, described at the top of the file. |
| `gbd_files.py` | | Reads the original GBD download from `gbd_files/` (see below) |
| `papers.py` | `Burke2024` | The values the MICROSIM validation paper compared against (PLOS ONE 2024). |
| | `Kantor2015` | Statin and BP drug use, NHANES 2007-2008, adults 20+ (JAMA 2015). |
| | `Rosinger2017` | The fall of total cholesterol, LDL and triglycerides in US adults, 1999-2000 to 2013-2014 (JAMA Cardiology 2017). |
| | `AFibPublished` | Diagnosed AFib by age in US populations of the 1990s (Kannel 1998, Go 2001). |

## Units and keys
- `GBD` tables are keyed by the outcome or risk factor name (`OutcomeType.X.value`,
  `DynamicRiskFactorsType.AFIB.value`, or a plain name where microsim has neither), then by sex, then by age group
  (`"50-54"`, `"95+"`). Values are shares of the people in the age group (GBD rate / 100,000), or new
  cases per person per year for incidence.
- The paper classes use the units of their source (percent, means); each class docstring says which.

## Who uses them
- `calibration.fit_afib_prevalence_shift` sets the level of the baseline AFib model
  (`risk_factors/afib_model.py`) from `GBD.prevalence`.
- `validation.py` prints simulation results next to them.
- `calibration.py` fits the starting prevalence models (cardiovascular, stroke) to `GBD.prevalence`.
  The coefficients now in the models are the fits to GBD figures for 1999, which are no longer kept, so
  they are to be refit to the 2019 figures; the tests in `test/test_calibration.py` that enforce
  "coefficients in the code = the fit" are switched off until then.

## The original GBD files
- `gbd_files/` holds the file downloaded from IHME, `gbd2023-usa-2019-by-age-10-causes-rate.csv`, and
  its citation. It is ignored by git: IHME's user agreement does not allow redistributing its data files,
  so the file stays on the machine of whoever downloaded it.
- The figures in `gbd.py` are typed from it. `test/test_reference.py` checks every one of them against the
  file when it is there and skips the check when it is not.
- To get it again or to add causes or years: the GBD Results tool, with the query written at the top of
  `gbd.py`; choose the metric **Rate** and the 5-year age groups.

## Adding a number
- Outside sources only. Our own results (cohort summaries, earlier MICROSIM runs) and numbers that are
  part of a model (relative risks, utilities, coefficients) do not belong here.
- Put the source next to it: the citation, or for GBD the exact query (cause, measure, metric, location,
  sex, year).
- GBD: use the **Rate** metric (per 100,000 people). The Percent metric means something else for
  incidence, and Number depends on the size of the age group.
