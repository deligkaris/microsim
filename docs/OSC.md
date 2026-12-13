# Running microsim at the Ohio Supercomputer Center (OSC)

Jobs are submitted to Slurm with a small script, `submic`, that sets up the environment, runs one
Python file on a compute node and brings the results back. `submic` is not in this repository; ask the
maintainer for a copy and put it on your `PATH`.

## Submit a job

```bash
submic myJob.py                                        # defaults: 1 node, 1 core, 1 hour
submic myJob.py --time=4:00:00 --ntasks-per-node=5     # any sbatch argument overrides a default
submic myJob.py --branch=someBranch --time=4:00:00     # run a snapshot of a git branch
```

- The first argument is the Python file; everything else is passed to `sbatch`.
- Run it from the folder that holds the job file. The whole folder is copied to the node, so keep it small.
- `--branch=` pins the branch to its current commit when you submit and runs that snapshot; the code
  folder itself is not touched. The branch must already exist in the code folder (run `git fetch` there
  first if it is new).

## What comes back

In the folder you submitted from:
- `myJob.log`: everything the job printed
- every `.csv` and `.png` file the job wrote in its working folder
- `stdout.txt`, `stderr.txt`: the setup messages, the wall time, and any error

Anything else the job writes is lost when it ends: print it, or save it as `.csv` or `.png`.

## The job file

```python
import multiprocessing as mp
import sys

import pandas as pd

from microsim.trials.trial import Trial
from microsim.trials.trial_description import NhanesTrialDescription
from microsim.trials.trial_outcome_assessor_factory import TrialOutcomeAssessorFactory
from microsim.trials.trial_type import TrialType

if __name__ == "__main__":
    print("python version...", sys.version, "\n")
    mp.set_start_method("spawn")
    pd.set_option("future.no_silent_downcasting", True)

    td = NhanesTrialDescription(
        trialType=TrialType.COMPLETELY_RANDOMIZED,
        blockFactors=list(),
        sampleSize=50000,
        duration=5,
        treatmentStrategies="noTreatment",
        nWorkers=5,
        personFilters=None,
        year=1999,
        nhanesWeights=True,
        distributions=False,
    )
    tr = Trial(td)
    tr.run()
    tr.analyze(TrialOutcomeAssessorFactory.get_trial_outcome_assessor())
    print(tr)
```

- **Everything after the imports goes under `if __name__ == "__main__":`.** Each worker re-imports the
  file, and without the guard every worker would rerun the whole job.
- **`nWorkers` = the cores you ask for** with `--ntasks-per-node`.
- **Print the Python version**; a manuscript will need it.
- The validation functions run the same way, for example
  `Validation.nhanes_treatment_effects(sampleSize=2000000, nWorkers=...)` inside the guard.

## Setting up as a new user

`submic` uses a conda environment shared by the project, which holds microsim's dependencies, and
imports microsim itself from a code folder. To use your own copy of the code:

```bash
git clone https://github.com/deligkaris/microsim.git /path/to/your/microsim
echo 'export MICROSIM_DIR=/path/to/your/microsim' >> ~/.bashrc
```

| Variable | What it sets | When to set it |
|---|---|---|
| `MICROSIM_DIR` | the code folder microsim is imported from | to use your own clone |
| `MICROSIM_BRANCH` | a branch to run, same as `--branch=` | rarely |
| `MICROSIM_ENV` | the conda environment | only with your own environment |
| `MICROSIM_CONDA_MODULE` | the conda module that is loaded | when OSC retires the default one |

Unset, each falls back to the project default written at the top of `submic`.

## Sizing a job

- **Memory:** a trial of 500,000 people holds about 22 GB of people.
- **Time:** ask for more than you expect; a job that reaches its time limit is stopped and returns no log.
- **Workers:** more is not always faster. On a laptop, `nhanes_treatment_effects` with 20,000 people
  took 9 minutes on 1 worker and 16 minutes on 4. Time a small case before a large run.
