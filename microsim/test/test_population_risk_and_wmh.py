"""Population outcome-risk distributions, the CV risk table with and without brain-scan findings,
and the WMH outcome summary."""

import contextlib
import io
import unittest

from microsim.outcomes.outcome import OutcomeType
from microsim.outcomes.wmh_outcome import WMHOutcome
from microsim.outcomes.wmh_severity import WMHSeverity
from microsim.population.population import Population
from microsim.population.population_factory import PopulationFactory
from microsim.population.population_model_repository import PopulationRepositoryType
from microsim.test.population_test_helpers import six_people_population

CV, WMH = OutcomeType.CARDIOVASCULAR, OutcomeType.WMH


def _printed(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args, **kwargs)
    return out.getvalue()


class TestOutcomeRiskDistributions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = PopulationFactory.get_nhanes_population(
            n=100, year=1999, personFilters=None, nhanesWeights=True
        )
        cls.pop.advance(2)

    def test_distribution_of_the_risk_of_people_alive(self):
        repository = self.pop._modelRepository[PopulationRepositoryType.OUTCOMES.value]
        risks = [
            repository._repository[CV].select_outcome_model_for_person(p).get_risk_for_person(p)
            for p in self.pop._people
            if p.is_alive
        ]
        distributions = self.pop.get_outcome_risk_distributions([CV])
        self.assertEqual([CV], list(distributions))
        self.assertEqual(Population._attr_stats(risks), distributions[CV])
        self.assertTrue(0 <= distributions[CV]["min"] <= distributions[CV]["max"] <= 1)

    def test_print(self):
        text = _printed(self.pop.print_outcome_risk_distributions, [CV])
        stats = self.pop.get_outcome_risk_distributions([CV])[CV]
        alive = Population.get_alive_people_count(self.pop._people)
        self.assertIn("Printing outcome risk distributions...", text)
        self.assertIn(f"alive people count=  {alive:<8}", text)
        self.assertIn(f"{'cv':>23} {Population._format_stats_row(stats, 3)}", text)


class TestScdCvRiskTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = PopulationFactory.get_kaiser_population(n=60)
        cls.counts = cls.pop.get_scd_cv_risk_proportions_counts()

    def test_counts_are_a_6_by_6_table_of_everyone_alive(self):
        self.assertEqual(6, len(self.counts))
        self.assertTrue(all(len(row) == 6 for row in self.counts))
        self.assertEqual(60, sum(sum(row) for row in self.counts))

    def test_matrices_from_hand_made_counts(self):
        matrices = Population.get_scd_cv_risk_proportion_matrices([[1, 2], [3, 4]])
        # rows are flipped, so the highest scan-specific risk bin comes first; total is 10
        self.assertEqual([[0.3, 0.4], [0.1, 0.2]], matrices["proportion"])
        self.assertEqual([[0.3, 0.4], [0.4, 0.6]], matrices["cumulative_column"])
        self.assertEqual([[0.3, 0.7], [0.1, 0.3]], matrices["cumulative_row"])

    def test_print_shows_three_tables(self):
        text = _printed(self.pop.print_scd_cv_risk_proportions_table)
        self.assertIn("proportion of people in risk bins", text)
        self.assertIn("cumulative (column-wise) proportion of people in risk bins", text)
        self.assertIn("cumulative (row-wise) proportion of people in risk bins", text)
        self.assertEqual(
            3, text.count("0.0-0.05 0.05-0.075 0.075-0.1 0.1-0.125 0.125-0.15 0.15-1.0")
        )
        matrices = Population.get_scd_cv_risk_proportion_matrices(self.counts)
        topRow = "".join(f"{item:> 9.2f} " for item in matrices["proportion"][0])
        self.assertIn(f"{'0.15-1.0':>23} {topRow}", text)


class TestWmhOutcomeSummary(unittest.TestCase):
    def _population(self):
        pop = six_people_population()
        no, mild, moderate, severe = (
            WMHSeverity.NO,
            WMHSeverity.MILD,
            WMHSeverity.MODERATE,
            WMHSeverity.SEVERE,
        )
        # (sbi, severity); None = white matter disease present but severity not determined
        findings = [(False, no), (True, mild), (False, mild), (True, None), (False, severe)]
        findings.append((False, moderate))
        for person, (sbi, severity) in zip(pop._people, findings):
            wmh = severity is not no
            person._outcomes[WMH].append(
                (person._age[0], WMHOutcome(False, sbi, wmh, severity is None, severity))
            )
        return pop

    def test_summary(self):
        summary = self._population().get_wmh_outcome_summary()
        self.assertAlmostEqual(1 / 6, summary["severity"]["no"])
        self.assertAlmostEqual(2 / 6, summary["severity"]["mild"])
        self.assertAlmostEqual(1 / 6, summary["severity"]["moderate"])
        self.assertAlmostEqual(1 / 6, summary["severity"]["severe"])
        self.assertAlmostEqual(1 / 6, summary["severity"]["unknown"])
        self.assertAlmostEqual(1.0, sum(summary["severity"].values()))
        self.assertAlmostEqual(2 / 6, summary["sbi"])

    def test_everyone_must_have_a_wmh_outcome(self):
        with self.assertRaises(RuntimeError):
            six_people_population().get_wmh_outcome_summary()

    def test_print(self):
        text = _printed(self._population().print_wmh_outcome_summary)
        self.assertIn("Printing a summary of the WMH outcome...", text)
        self.assertIn(f"{'mild':>23} {2 / 6:>6.2f}", text)
        self.assertIn(f"unknown {1 / 6:>6.2f}", text)
        self.assertIn(f"TRUE {2 / 6:>6.2f}", text)


if __name__ == "__main__":
    unittest.main()
