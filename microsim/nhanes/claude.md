# NHANES Dataframe Build

Downloads the NHANES files from CDC and rebuilds the dataframe microsim reads,
`data/fullyImputedDataset.dta`. Nothing stored outside the repo is needed.

## Run

```bash
poetry run build-nhanes            # writes microsim/nhanes/built/fullyImputedDataset.dta
poetry run build-nhanes --install  # also replaces microsim/data/fullyImputedDataset.dta
```

- Raw CDC files go to `microsim/nhanes/raw/<cycle>/` and are kept, so a second run downloads nothing.
- `raw/` and `built/` are ignored by git.
- Cycles: 1999-2000 to 2017-2018. People of every age are kept.

## Where the code comes from

The code is the notebook `buildNHANESImputedDataset-updated2026.ipynb`, moved here and organized: one
file per section of the notebook, each section a function, the notebook's names kept.

| File | Notebook cells | Content |
|---|---|---|
| `download.py` | 3, 4, 5 | `downloadYear`, the lists of CDC file names per cycle, the drug class table |
| `load.py` | 8, first half | `loadYear` (demographics file + every other file of the cycle merged by `SEQN`), `convertMedsToMedSummaryFiles` (medication rows to one row per person), the CDC code to column name table |
| `derive.py` | 8, second half; 9; 19 | physical activity, smoking status, mean SBP/DBP, drinks per week, the 1999-2000 creatinine correction, the fixed values for people under 20 |
| `impute.py` | 28, 31 | MICE imputation, the notebook's formulas, 20 cycles |
| `build.py` | 51 | the export, and `build()`, which runs the steps in order |

## Differences from the notebook

1. Folders are created by the code; paths are inside `microsim/nhanes/`.
2. Downloads use the standard library (the notebook used the `wget` package).
3. The 1999-2003 labs come from CDC's own files (`LAB13`, `LAB13AM`, `LAB10` and the B and C versions).
   The build stops if a lab has no measured value in a survey year.
4. No mortality: the linked mortality files are not used and the file has no `diedBy2015` /
   `diedBy2011` columns.
5. The glucose and diabetes questionnaire files are not downloaded; no variable was taken from them.
6. The imputation has a fixed seed (`impute.SEED`) and the file is written with a fixed time stamp, so
   every build gives the same file, byte for byte.
7. Eight columns that are used by the imputation but never read by microsim are not exported
   (`build.COLUMNS_NOT_EXPORTED`). The notebook's side files are not written.
8. People who answered "no prescription drugs" get 0 BP drugs and no statin. The notebook left them
   missing, so the imputation put about 10% of these adults on a BP drug and 8% on a statin. Still
   imputed: people who did not answer, or who answered yes with a drug NHANES could not identify.

## Columns of the file

`index` (row number), `year`, `WTINT2YR` (survey weight), `age`, `gender`, `raceEthnicity`,
`education`, `smokingStatus`, `timeInUS`, `meanSBP`, `meanDBP`, `a1c`, `hdl`, `ldl`, `trig`,
`tot_chol`, `bmi`, `waist`, `serumCreatinine`, `alcoholPerWeek`, `anyPhysicalActivity`,
`antiHypertensive` (number of BP drugs), `statin`, `selfReportStrokeAge`, `selfReportMIAge`.

`person/person_factory.py` (`microsimToNhanes`) maps these names to microsim's.

## Tests

`test/test_nhanes_build.py` runs the functions on small hand-made tables; it needs no network.
