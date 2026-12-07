"""Population distribution summaries and their printed reports, on the six hand-built people of
population_test_helpers.six_people: sbp 100 to 150 in steps of 10; E (sbp 140) dies in wave 1."""

import contextlib
import io
import unittest

import numpy as np

from microsim.population.population import Population
from microsim.risk_factors.gender import NHANESGender
from microsim.risk_factors.race_ethnicity import RaceEthnicity
from microsim.test.population_test_helpers import six_people_population


def _printed(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args, **kwargs)
    return out.getvalue()


class TestSummaryHelpers(unittest.TestCase):
    def test_attr_stats(self):
        stats = Population._attr_stats([1, 2, 3, 4, 10])
        self.assertEqual(
            {"min": 1.0, "q25": 2.0, "median": 3.0, "q75": 4.0, "max": 10.0, "mean": 4.0},
            {k: v for k, v in stats.items() if k != "sd"},
        )
        self.assertAlmostEqual(float(np.std([1, 2, 3, 4, 10])), stats["sd"])
        self.assertTrue(all(type(v) is float for v in stats.values()))

    def test_attr_proportions_are_in_sorted_value_order(self):
        proportions = Population._attr_proportions([2, 0, 2, 1, 2])
        self.assertEqual({0: 0.2, 1: 0.2, 2: 0.6}, proportions)
        self.assertEqual([0, 1, 2], list(proportions))

    def test_format_stats_row(self):
        stats = Population._attr_stats([1, 2, 3, 4, 10])
        row = Population._format_stats_row(stats, 1)
        self.assertEqual("    1.0     2.0     3.0     4.0    10.0     4.0     3.2", row)
        self.assertIn("  3.162", Population._format_stats_row(stats, 3))

    def test_print_helpers(self):
        self.assertEqual(" " * 25 + " " + "-" * 53 + "\n", _printed(Population._print_rule))
        header = _printed(Population._print_stats_header)
        self.assertEqual(["min", "0.25", "med", "0.75", "max", "mean", "sd"], header.split())
        proportions = _printed(Population._print_proportions_header)
        self.assertEqual(["proportions", "-" * 11], proportions.split())

    def test_categorical_variables_key(self):
        key = Population.get_categorical_variables_key()
        self.assertIn("Categorical Variables Key", key)
        self.assertIn("raceEthnicity  1: MEXICAN_AMERICAN", key)
        self.assertIn("4: NON_HISPANIC_BLACK", key)
        self.assertIn("gender  1: MALE, 2: FEMALE", key)
        self.assertIn("smokingStatus  0: NEVER", key)
        self.assertIn("boolean variables  0: False, 1: True", key)
        self.assertNotIn(", \n", key)  # no trailing separator at the end of a line


class TestSummaryAtIndex(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_continuous_at_baseline_uses_everyone(self):
        sbp = self.pop.get_summary_at_index(0)["continuous"]["sbp"]
        self.assertEqual(
            (100.0, 150.0, 125.0, 125.0), (sbp["min"], sbp["max"], sbp["mean"], sbp["median"])
        )

    def test_continuous_at_the_last_year_uses_people_still_alive(self):
        sbp = self.pop.get_summary_at_index(-1)["continuous"]["sbp"]  # without E (140)
        self.assertEqual((100.0, 150.0, 122.0), (sbp["min"], sbp["max"], sbp["mean"]))

    def test_someone_who_died_in_a_wave_does_not_count_at_it(self):
        sbp = self.pop.get_summary_at_index(1)["continuous"]["sbp"]  # E died during wave 1
        self.assertEqual(122.0, sbp["mean"])

    def test_continuous_holds_risk_factors_then_treatments(self):
        continuous = list(self.pop.get_summary_at_index(0)["continuous"])
        self.assertEqual("age", continuous[0])
        self.assertEqual("antiHypertensiveCount", continuous[-1])
        self.assertNotIn("afib", continuous)
        self.assertNotIn("statin", continuous)

    def test_proportions(self):
        proportions = self.pop.get_summary_at_index(0)["proportions"]
        self.assertEqual({NHANESGender.MALE: 0.5, NHANESGender.FEMALE: 0.5}, proportions["gender"])
        race = proportions["raceEthnicity"]
        self.assertAlmostEqual(3 / 6, race[RaceEthnicity.NON_HISPANIC_WHITE])
        self.assertAlmostEqual(2 / 6, race[RaceEthnicity.NON_HISPANIC_BLACK])
        self.assertAlmostEqual(1 / 6, race[RaceEthnicity.MEXICAN_AMERICAN])
        self.assertEqual({0: 1.0}, proportions["statin"])
        self.assertEqual({0: 1.0}, proportions["afib"])  # booleans are reported as 0 / 1
        self.assertEqual({1: 1.0}, proportions["anyPhysicalActivity"])

    def test_proportions_at_the_last_year(self):
        gender = self.pop.get_summary_at_index(-1)["proportions"]["gender"]  # without E, a man
        self.assertEqual({NHANESGender.MALE: 0.4, NHANESGender.FEMALE: 0.6}, gender)

    def test_population_and_people_versions_agree(self):
        self.assertEqual(
            Population.get_people_summary_at_index(self.pop._people, 0),
            self.pop.get_summary_at_index(0),
        )


class TestPrintedSummaries(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def _sbp_row(self, index):
        stats = self.pop.get_summary_at_index(index)["continuous"]["sbp"]
        return f"{'sbp':>23} {Population._format_stats_row(stats, 1)}"

    def test_print_summary_at_index(self):
        text = _printed(self.pop.print_summary_at_index, 0)
        self.assertIn("Printing a summary of risk factors and default treatments...", text)
        self.assertIn(self._sbp_row(0), text)
        self.assertIn(f"{'gender':>23}\n", text)
        self.assertIn(f"{NHANESGender.MALE:>23} {0.5: 6.2f}", text)
        self.assertIn("Categorical Variables Key", text)

    def test_print_baseline_summary(self):
        text = _printed(self.pop.print_baseline_summary)
        self.assertIn("Printing a summary at baseline...", text)
        self.assertIn(self._sbp_row(0), text)

    def test_print_lastyear_summary(self):
        text = _printed(self.pop.print_lastyear_summary)
        self.assertIn("Printing a summary at the last year of the simulation...", text)
        self.assertIn(self._sbp_row(-1), text)
        self.assertNotIn(self._sbp_row(0), text)

    def test_comparison_shows_both_populations(self):
        other = six_people_population()
        other._people = other._people.iloc[[0, 1]]  # A and B: sbp 100, 110; a man and a woman
        text = _printed(self.pop.print_summary_at_index_comparison, other, 0)
        selfStats = self.pop.get_summary_at_index(0)["continuous"]["sbp"]
        otherStats = other.get_summary_at_index(0)["continuous"]["sbp"]
        self.assertIn(
            f"{'sbp':>23} {Population._format_stats_row(selfStats, 1)} "
            f"{Population._format_stats_row(otherStats, 1)}",
            text,
        )
        self.assertIn("self", text)
        self.assertIn("other", text)
        # a category missing from the other population is shown as 0
        self.assertIn(f"{RaceEthnicity.MEXICAN_AMERICAN:>23} {1 / 6: 6.2f} {0.0: 6.2f}", text)
        self.assertIn("Categorical Variables Key", text)

    def test_baseline_and_lastyear_comparisons(self):
        other = six_people_population()
        baseline = _printed(self.pop.print_baseline_summary_comparison, other)
        self.assertIn("Printing a summary comparison at baseline...", baseline)
        self.assertIn(self._sbp_row(0), baseline)
        lastyear = _printed(self.pop.print_lastyear_summary_comparison, other)
        self.assertIn(
            "Printing a summary comparison at the last year of the simulation...", lastyear
        )
        self.assertIn(self._sbp_row(-1), lastyear)

    def test_people_comparison_is_what_the_population_one_prints(self):
        other = six_people_population()
        self.assertEqual(
            _printed(
                Population.print_people_summary_at_index_comparison,
                self.pop._people,
                other._people,
                0,
            ),
            _printed(self.pop.print_summary_at_index_comparison, other, 0),
        )


if __name__ == "__main__":
    unittest.main()
