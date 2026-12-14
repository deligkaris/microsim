# NHANES validation of microsim, as a job for OSC (the script version of nhanesValidation.ipynb).
# Submit with:  submic nhanesValidation.py --time=12:00:00 --ntasks-per-node=5

import multiprocessing as mp
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")  # no screen on a compute node: figures are saved, not shown

import pandas as pd  # noqa: E402

from microsim.validation import Validation  # noqa: E402

# everything below runs only in the main process, not in the workers
if __name__ == "__main__":
    print("python version...", sys.version, "\n")
    mp.set_start_method("spawn")
    pd.set_option("future.no_silent_downcasting", True)

    nWorkers = 5  # the same number as --ntasks-per-node
    # sampleSize should be at least 0.5 million for good treatment effect estimates
    # use a smaller one, eg 10,000, to see how this works
    sampleSize = 70000
    # figures go to the job's folder on the node; submic copies the .png files back
    figureFolder = os.environ.get("TMPDIR", ".")

    start = time.time()

    # baseline simulated populations, next to Burke 2024, Kantor 2015 and GBD 2019
    baselineResults = Validation.nhanes_baseline_pop()

    # risk factors, events and dementia over time, by group, and new AFib cases
    overTimeResults = Validation.nhanes_over_time(nWorkers=nWorkers, path=figureFolder)

    # the by-group comparison for other NHANES survey years (1999 to 2017 in steps of 2)
    # Validation.nhanes_over_time_by_group(startYear=2007, endYear=2017, nWorkers=nWorkers)

    # blood pressure treatment effects
    startTreatment = time.time()
    treatmentEffectsResults = Validation.nhanes_treatment_effects(
        sampleSize=sampleSize, nWorkers=nWorkers
    )
    print(f"\ntreatment effects took {(time.time() - startTreatment) / 60:.0f} minutes")

    print(f"\nthe whole validation took {(time.time() - start) / 60:.0f} minutes")
