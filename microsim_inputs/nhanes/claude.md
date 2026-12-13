# NHANES Dataframe Build

Downloads the NHANES files from CDC and builds the dataframe microsim reads,
`microsim/data/fullyImputedDataset.dta`: one row per NHANES participant, all ages, survey cycles 1999-2000
to 2017-2018 (101,316 rows), with no missing value in any risk factor or treatment.

## Run

```bash
poetry run build-nhanes            # writes microsim_inputs/nhanes/built/fullyImputedDataset.dta
poetry run build-nhanes --install  # also replaces microsim/data/fullyImputedDataset.dta
```

- The first run downloads about 300 MB into `microsim_inputs/nhanes/raw/<cycle>/`; later runs reuse the files.
  A build takes about 1.5 minutes.
- `raw/` and `built/` are ignored by git.
- The same code and raw files always give the same file, byte for byte (fixed imputation seed
  `impute.SEED`, fixed time stamp in the Stata file).

## The steps

`build.build()` runs them in this order.

| Step | File | What it does |
|---|---|---|
| 1. Download | `download.py` | `download_all` fetches the CDC files of every cycle; `get_drug_datafile` fetches the CDC drug table and flags BP drugs and statins |
| 2. Load | `load.py` | `load_all_years` merges each cycle's files by participant (`SEQN`), renames the CDC codes, stacks the cycles |
| 3. Derive | `derive.py` | `derive_variables` turns the raw answers into the variables microsim uses |
| 4. Impute | `impute.py` | `impute` fills every missing value |
| 5. Export | `build.py` | `export` restores the columns that must not be imputed, drops the helper columns, writes the file |

### 1. Download
- Files per cycle: demographics, medical conditions, smoking, alcohol, physical activity, blood pressure
  (measurements and questionnaire), body measures, A1c, lipids, metabolic panel (creatinine), urine
  albumin, prescription drugs. CDC changed the lab file names in 2005; both sets are listed.
- A file already in `raw/` is not downloaded again. A partial download never gets the final name.

### 2. Load
- `loadYear` starts from the demographics file and left-merges every other file of the cycle, so
  everyone in the demographics file is kept.
- CDC variable names that changed between cycles are mapped to one name (`alternateNames`); a variable
  a cycle does not have becomes a missing column.
- Medication (`convertMedsToMedSummaryFiles`): the prescription file has one row per drug. It is
  joined to the drug table and summed to one row per person: number of BP drugs, statin.
  - answered "no prescription drugs": 0 BP drugs, no statin
  - did not answer, or answered yes with a drug NHANES could not identify: missing, imputed in step 4
- The build stops if a lab (lipids, A1c, creatinine) has no measured value in some survey year.

### 3. Derive
- `serumCreatinine`: 1999-2000 values corrected with CDC's formula (1.013 x value + 0.147).
- `anyPhysicalActivity`: 1 if any moderate or vigorous activity, or walking/bicycling, is reported.
- `smokingStatus`: 2 current, 1 former (100+ cigarettes, not smoking now), 0 never.
- `education`: refused, don't know and missing become category 4 (the most common).
- `meanSBP`, `meanDBP`: mean of the up to 4 readings. A mean DBP under 40 becomes missing.
- `alcoholPerWeek`: drinks on a drinking day x drinking days per week. Never-drinkers and people who
  did not drink in the past year get 0; refused / don't know become missing.
- People under 20 get fixed values: less than high school, never smoker, 0 drinks, active.
  (Their treatments are set to none later, by `PopulationFactory.get_nhanesDf`.)

### 4. Impute
- Method: chained equations (statsmodels `MICEData`), 20 cycles, one linear formula per variable with
  all the other variables as predictors.
- Imputed: A1c, HDL, LDL, triglycerides, total cholesterol, BMI, waist, weight, SBP, DBP, physical
  activity, alcohol, creatinine, urine albumin, number of BP drugs, statin.
- LDL and triglycerides are left out of each other's formulas (they are missing together).
- The BP drug formula also uses self-reported hypertension, self-reported BP medication and whether
  BP is above 140/90.

### 5. Export
- `timeInUS` is not imputed: missing means born in the US.
- Race, smoking status, education and the self-reported stroke and MI ages are taken as derived, not
  from the imputation.
- Columns used only inside the build are dropped (`build.COLUMNS_NOT_EXPORTED`).

## Columns of the file

`index` (row number), `year`, `WTINT2YR` (survey weight), `age`, `gender`, `raceEthnicity`,
`education`, `smokingStatus`, `timeInUS`, `meanSBP`, `meanDBP`, `a1c`, `hdl`, `ldl`, `trig`,
`tot_chol`, `bmi`, `waist`, `serumCreatinine`, `alcoholPerWeek`, `anyPhysicalActivity`,
`antiHypertensive` (number of BP drugs), `statin`, `selfReportStrokeAge`, `selfReportMIAge`.

`person/person_factory.py` (`microsimToNhanes`) maps these names to microsim's. The file has nothing
on mortality.

## Tests

`microsim_inputs/test/test_nhanes_build.py` runs the functions on small hand-made tables; it needs no network.
