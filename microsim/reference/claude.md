# Reference Numbers

Figures from outside sources that a simulation result is compared with, or that a starting model is
fit to. Numbers only: nothing here simulates, compares or fits.

```python
from microsim.reference import GBD, Burke2024, Kantor2015, AFibPublished
```

| File | Class | Content |
|---|---|---|
| `gbd.py` | `GBD` | Global Burden of Disease figures by age group. `GBD.prevalence`: cardiovascular disease, stroke, MI (USA 1999, by sex, ages 50-74), epilepsy (USA 2023), AFib (USA 2019, by sex). `GBD.incidence`: epilepsy (USA 2023), AFib (USA 2019, by sex). |
| `papers.py` | `Burke2024` | The values the MICROSIM validation paper compared against (PLOS ONE 2024). |
| | `Kantor2015` | Statin and BP drug use, NHANES 2007-2008, adults 20+ (JAMA 2015). |
| | `AFibPublished` | Diagnosed AFib by age in US populations of the 1990s (Kannel 1998, Go 2001). |

## Units and keys
- `GBD` tables are keyed by the outcome or risk factor name (`OutcomeType.X.value`,
  `DynamicRiskFactorsType.AFIB.value`), then by sex where the source is split by sex, then by age group
  (`"50-54"`, `"95+"`). Values are shares of the people in the age group (GBD rate / 100,000), or new
  cases per person per year for incidence.
- The paper classes use the units of their source (percent, means); each class docstring says which.

## Who uses them
- `validation.py` prints simulation results next to them.
- `calibration.py` fits the starting prevalence models (cardiovascular, stroke) to `GBD.prevalence`;
  `test/test_calibration.py` checks that the fitted numbers in the code equal the fit.

## Adding a number
- Outside sources only. Our own results (cohort summaries, earlier MICROSIM runs) and numbers that are
  part of a model (relative risks, utilities, coefficients) do not belong here.
- Put the source next to it: the citation, or for GBD the exact query (cause, measure, metric, location,
  sex, year).
- GBD: use the **Rate** metric (per 100,000 people). The Percent metric means something else for
  incidence, and Number depends on the size of the age group.
