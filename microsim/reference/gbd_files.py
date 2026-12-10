"""Reads the GBD file downloaded from IHME, kept in reference/gbd_files/. That folder is not in
the repository: IHME's user agreement does not allow redistributing its data files. The figures
in gbd.py are typed from the file; test/test_reference.py checks them against it when the file
is there."""

import os

import pandas as pd

GBD_FILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gbd_files")
# the download the figures of gbd.py come from
GBD_FILE = "gbd2023-usa-2019-by-age-10-causes-rate.csv"


def read_results_tool_export(fileName=GBD_FILE):
    """A rate export of the GBD Results tool as a table with columns cause, measure, sex (male,
    female, both), age (the group as in gbd.py, for example "50-54" or "95+") and rate (per
    100,000); returns None when the file is not in gbd_files/."""
    path = os.path.join(GBD_FILES_DIR, fileName)
    if not os.path.exists(path):
        return None
    rows = pd.read_csv(path)
    rows = rows[rows.metric_name == "Rate"]
    return pd.DataFrame(
        {
            "cause": rows.cause_name,
            "measure": rows.measure_name.str.lower(),
            "sex": rows.sex_name.str.lower(),
            "age": rows.age_name.str.replace(" years", ""),
            "year": rows.year,
            "rate": rows.val,
        }
    )
