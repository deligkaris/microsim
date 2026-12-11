import contextlib
import io
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from microsim.validation import Validation

CONTINUOUS = list(Validation._OVER_TIME_CONTINUOUS)
SHARES = list(Validation._OVER_TIME_SHARES)


def _frame(n, sbp, statin, gender=1, race=3, age=50):
    """n people: every continuous variable is 100 +- 10, SBP is sbp +- 10, statin has the given
    share and the other yes/no variables are all no."""
    frame = pd.DataFrame({v: 100 + np.tile([-10.0, 10.0], n // 2) for v in CONTINUOUS})
    frame["sbp"] = sbp + np.tile([-10.0, 10.0], n // 2)
    for v in SHARES:
        frame[v] = 0.0
    frame["statin"] = (np.arange(n) < statin * n).astype(float)
    frame["age"], frame["gender"], frame["race"] = float(age), gender, race
    return frame


def _cell(table, group, variable):
    rows = table[(table["group"] == group) & (table["variable"] == variable)]
    assert len(rows) == 1
    return rows.iloc[0]


class TestGroupTable(unittest.TestCase):
    def setUp(self):
        self.tables = Validation._over_time_groups()

    def test_tables_and_groups(self):
        self.assertEqual(
            ["by age group", "by sex", "by race", "men by age group", "women by age group"],
            list(self.tables),
        )
        labels = [label for label, _ in self.tables["by age group"]]
        self.assertEqual(["all", "36-45", "46-55", "56-65", "66-75", "76+"], labels)
        self.assertEqual("women 76+", self.tables["women by age group"][-1][0])

    def test_mean_gap_is_in_nhanes_standard_deviations(self):
        nhanes = _frame(100, sbp=120, statin=0.3)
        table = Validation._group_table(_frame(100, sbp=121, statin=0.3), nhanes, self.tables)
        cell = _cell(table, "all", "sbp")
        self.assertAlmostEqual(1 / nhanes["sbp"].std(), cell["gap"])
        self.assertFalse(cell["off"])  # 1 mmHg with SD 10: within 0.3 SD
        table = Validation._group_table(_frame(100, sbp=125, statin=0.3), nhanes, self.tables)
        cell = _cell(table, "all", "sbp")
        self.assertTrue(cell["off"] and cell["offOnMean"])

    def test_spread_alone_marks_a_cell_off_but_not_on_the_mean(self):
        sim = _frame(100, sbp=120, statin=0.3)
        sim["sbp"] = 120 + 2 * (sim["sbp"] - 120)  # same mean, twice the SD
        table = Validation._group_table(sim, _frame(100, sbp=120, statin=0.3), self.tables)
        cell = _cell(table, "all", "sbp")
        self.assertAlmostEqual(2.0, cell["sdRatio"])
        self.assertTrue(cell["off"])
        self.assertFalse(cell["offOnMean"])

    def test_shares_are_compared_in_points(self):
        nhanes = _frame(100, sbp=120, statin=0.30)
        table = Validation._group_table(_frame(100, sbp=120, statin=0.34), nhanes, self.tables)
        self.assertFalse(_cell(table, "all", "statin")["off"])
        table = Validation._group_table(_frame(100, sbp=120, statin=0.40), nhanes, self.tables)
        cell = _cell(table, "all", "statin")
        self.assertAlmostEqual(0.10, cell["gap"])
        self.assertTrue(cell["off"])
        self.assertTrue(np.isnan(cell["sdRatio"]))

    def test_groups_select_the_right_people(self):
        sim = pd.concat(
            [_frame(10, 110, 0, gender=1, race=1, age=40), _frame(20, 150, 0, gender=2, race=2)]
        )
        table = Validation._group_table(sim, sim, self.tables)
        self.assertEqual(10, _cell(table, "men", "sbp")["nSimulated"])
        self.assertAlmostEqual(150, _cell(table, "women", "sbp")["simulated"])
        self.assertEqual(30, _cell(table, "hispanic", "sbp")["nSimulated"])  # codes 1 and 2 pooled
        self.assertEqual(10, _cell(table, "men 36-45", "sbp")["nSimulated"])
        self.assertEqual(20, _cell(table, "women 46-55", "sbp")["nSimulated"])

    def test_empty_group_is_a_dash_and_not_counted(self):
        sim = _frame(10, 120, 0.3)
        table = Validation._group_table(sim, sim, self.tables)
        self.assertFalse(_cell(table, "black", "sbp")["off"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation._print_group_table("by race", table[table["table"] == "by race"])
        self.assertIn("- ", out.getvalue())
        self.assertIn("cells marked *: 0 of 48", out.getvalue())

    def test_printed_table_states_the_rule(self):
        nhanes = _frame(100, sbp=120, statin=0.3)
        table = Validation._group_table(_frame(100, sbp=130, statin=0.3), nhanes, self.tables)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation._print_group_table("by sex", table[table["table"] == "by sex"])
        text = out.getvalue()
        self.assertIn(
            "* = off: the mean differs by more than 0.3 NHANES standard deviations", text
        )
        self.assertIn("(10 percentage points for shares)", text)
        self.assertIn("under 0.7 or over 1.3", text)
        self.assertIn("130.0/120.0*", text)
        self.assertIn("30/30 ", text)

    def test_rule_text_follows_the_tolerances(self):
        with mock.patch.object(Validation, "overTimeMeanTolerance", 0.25):
            self.assertIn("more than 0.25 NHANES", Validation._off_rule())


class TestOverTimeYears(unittest.TestCase):
    def test_years_between_survey_years(self):
        self.assertEqual(18, Validation._over_time_years(1999, 2017))
        self.assertEqual(10, Validation._over_time_years(2007, 2017))

    def test_other_years_are_refused(self):
        for start, end in [(2000, 2017), (1999, 2018), (2017, 1999), (2007, 2007)]:
            with self.assertRaises(ValueError):
                Validation._over_time_years(start, end)

    def test_shorter_spans_add_a_younger_age_group(self):
        labels = [label for label, _ in Validation._over_time_groups(lowAge=28)["by age group"]]
        self.assertEqual(["all", "28-35", "36-45", "46-55", "56-65", "66-75", "76+"], labels)

    def test_time_in_us_filter(self):
        # bands: 3 = 5-<10 years, 4 = 10-<15, 5 = 15-<20; NaN = US-born; 77 = refused
        def kept(nYears):
            keep = Validation._in_us_since(nYears)
            return [bool(keep({"timeInUS": band})) for band in (np.nan, 3, 4, 5, 9, 77)]

        self.assertEqual([True, False, False, True, True, False], kept(18))
        self.assertEqual([True, False, True, True, True, False], kept(10))
        self.assertEqual([True, True, True, True, True, False], kept(6))


class TestOverTimeByGroupRuns(unittest.TestCase):
    def test_small_run(self):
        out = io.StringIO()
        with mock.patch.object(Validation, "overTimePopSize", 300):
            with contextlib.redirect_stdout(out):
                table = Validation.nhanes_over_time_by_group(nWorkers=1)
        self.assertEqual((6 + 2 + 3 + 10) * 16, len(table))
        self.assertIn("\nBY AGE GROUP\n", out.getvalue())
        self.assertIn("\nmean: simulated mean / NHANES mean\n", out.getvalue())
        self.assertIn("WOMEN BY AGE GROUP", out.getvalue())
        allSbp = _cell(table, "all", "sbp")
        self.assertTrue(90 < allSbp["simulated"] < 160 and 90 < allSbp["nhanes"] < 160)

    def test_small_run_from_other_years(self):
        out = io.StringIO()
        with mock.patch.object(Validation, "overTimePopSize", 300):
            with contextlib.redirect_stdout(out):
                table = Validation.nhanes_over_time_by_group(
                    nWorkers=1, startYear=2011, endYear=2013
                )
        self.assertEqual((7 + 2 + 3 + 12) * 16, len(table))
        self.assertIn("BY GROUP, 2011 TO 2013", out.getvalue())
        self.assertIn("alive after 2 years; NHANES 2013", out.getvalue())
        self.assertIn("20-35", out.getvalue())


if __name__ == "__main__":
    unittest.main()
