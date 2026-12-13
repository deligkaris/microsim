"""Population incidence, prevalence and standardized-rate functions, on the six hand-built people
of population_test_helpers.six_people (see its docstring for who has what)."""

import contextlib
import io
import unittest

from microsim.outcomes.outcome import OutcomeType
from microsim.population.population_factory import PopulationFactory
from microsim.test.population_test_helpers import six_people_population

STROKE, MI = OutcomeType.STROKE, OutcomeType.MI


def _printed(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args, **kwargs)
    return out.getvalue()


class TestLifetimePrevalenceAndCumulativeIncidence(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_lifetime_prevalence_counts_prior_and_in_sim_alive_or_dead(self):
        # stroke ever: A, B, E of 6
        self.assertAlmostEqual(3 / 6, self.pop.get_outcome_lifetime_prevalence(STROKE))
        # stroke or MI ever: all but D
        self.assertAlmostEqual(5 / 6, self.pop.get_any_outcome_lifetime_prevalence([STROKE, MI]))

    def test_cumulative_incidence_excludes_people_with_a_prior_outcome(self):
        # at risk of a first stroke: all but B; of those A and E had one
        self.assertAlmostEqual(2 / 5, self.pop.get_outcome_cumulative_incidence(STROKE))
        # no prior stroke or MI: A, C, D, E; A, C, E had an event
        self.assertAlmostEqual(3 / 4, self.pop.get_any_outcome_cumulative_incidence([STROKE, MI]))

    def test_cumulative_incidence_is_zero_when_nobody_is_at_risk(self):
        pop = six_people_population()
        pop._people = pop._people.iloc[[1]]  # B only: stroke before the simulation
        self.assertEqual(0, pop.get_outcome_cumulative_incidence(STROKE))
        self.assertEqual(0, pop.get_any_outcome_cumulative_incidence([STROKE, MI]))


class TestOutcomeIncidence(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_by_single_age(self):
        incidence = self.pop.get_outcome_incidence(STROKE, groups=False)
        byAge = incidence["by_age"]
        # the only person at risk at 61 is A, at 81 is E; both had the event at that age
        self.assertEqual(1, byAge[61])
        self.assertEqual(1, byAge[81])
        self.assertEqual(0, byAge[60])
        self.assertNotIn(62, byAge)  # A is no longer at risk after the stroke at 61
        self.assertNotIn(72, byAge)  # B was never at risk of a first stroke
        self.assertEqual(sorted(byAge), list(byAge))

    def test_by_age_group(self):
        byAge = self.pop.get_outcome_incidence(STROKE, groups=True)["by_age"]
        # 60-64: A at 60, 61 and C at 64 are 3 person-years, 1 event
        self.assertAlmostEqual(1 / 3, byAge["60-64"])
        # 80-84: E at 80, 81, 1 event
        self.assertAlmostEqual(1 / 2, byAge["80-84"])
        self.assertEqual(0, byAge["50-54"])
        self.assertEqual(["50-54", "60-64", "65-69", "80-84"], list(byAge))

    def test_pooled_rates(self):
        incidence = self.pop.get_outcome_incidence(STROKE)
        # person-years at risk: A 2, B 0, C 4, D 4, E 2, F 4 = 16; events 2
        self.assertAlmostEqual(2 / 16, incidence["pooled_overall"])
        # ages 65+: C 65-67, E 80-81, F 66-69 = 9 person-years; 1 event (E)
        self.assertAlmostEqual(1 / 9, incidence["pooled_65_plus"])

    def test_no_person_years_gives_zero(self):
        pop = six_people_population()
        pop._people = pop._people.iloc[[1]]
        incidence = pop.get_outcome_incidence(STROKE)
        self.assertEqual(0, incidence["pooled_overall"])
        self.assertEqual(0, incidence["pooled_65_plus"])

    def test_print_shows_the_rates(self):
        text = _printed(self.pop.print_outcome_incidence, STROKE)
        self.assertIn("stroke incidence rate (first incidence only)", text)
        self.assertIn("pooled over the 4 simulated years, per person per year at risk", text)
        self.assertIn(f"{'60-64':>23} {1 / 3:7.4f}", text)
        self.assertIn(f"{'rate (>=65)':>23} {1 / 9:7.4f}", text)
        self.assertIn(f"{'rate (overall)':>23} {2 / 16:7.4f}", text)

    def test_print_uses_a_summary_it_is_given(self):
        summary = {"by_age": {"40-44": 0.5}, "pooled_65_plus": 0.25, "pooled_overall": 0.75}
        text = _printed(self.pop.print_outcome_incidence, STROKE, summary=summary)
        self.assertIn(f"{'40-44':>23} {0.5:7.4f}", text)
        self.assertIn(f"{0.75:7.4f}", text)


class TestOutcomePrevalence(unittest.TestCase):
    """Alive: A 63, B 73, C 67, D 53, F 69. With a stroke: A, B."""

    def setUp(self):
        self.pop = six_people_population()

    def test_by_single_age(self):
        prevalence = self.pop.get_prevalence_by_age(STROKE)
        self.assertEqual({53: 0, 63: 1, 67: 0, 69: 0, 73: 1}, dict(prevalence))

    def test_by_age_group(self):
        prevalence = self.pop.get_prevalence_by_age(STROKE, groups=True)
        self.assertEqual({"50-54": 0, "60-64": 1, "65-69": 0, "70-74": 1}, dict(prevalence))

    def test_dead_people_are_not_counted(self):
        self.assertNotIn(81, self.pop.get_prevalence_by_age(STROKE))

    def test_prior_outcomes_count(self):
        # F had an MI before the simulation, C during it
        self.assertEqual(1, self.pop.get_prevalence_by_age(MI)[69])
        self.assertEqual(1, self.pop.get_prevalence_by_age(MI)[67])

    def test_by_age_and_gender(self):
        prevalence = self.pop.get_prevalence_by_age(STROKE, byGender=True)
        self.assertEqual({63: 1, 67: 0}, dict(prevalence["male"]))  # A, C
        self.assertEqual({53: 0, 69: 0, 73: 1}, dict(prevalence["female"]))  # D, F, B

    def test_by_gender(self):
        prevalence = self.pop.get_prevalence_by_gender(STROKE)
        self.assertAlmostEqual(1 / 2, prevalence["male"])  # A of A, C
        self.assertAlmostEqual(1 / 3, prevalence["female"])  # B of B, D, F

    def test_by_gender_with_nobody_of_a_gender(self):
        pop = six_people_population()
        pop._people = pop._people.iloc[[0, 2]]  # men only
        self.assertEqual(0, pop.get_prevalence_by_gender(STROKE)["female"])

    def test_pooled(self):
        prevalence = self.pop.get_outcome_prevalence(STROKE)
        self.assertAlmostEqual(2 / 5, prevalence["pooled_overall"])
        self.assertAlmostEqual(1 / 3, prevalence["pooled_65_plus"])  # B of B, C, F
        self.assertEqual({"50-54": 0, "60-64": 1, "65-69": 0, "70-74": 1}, prevalence["by_age"])

    def test_print_shows_the_rates(self):
        text = _printed(self.pop.print_outcome_prevalence, STROKE)
        self.assertIn("stroke prevalence rate", text)
        self.assertIn(f"{'70-74':>23} {1:7.4f}", text)
        self.assertIn(f"{'pooled (>=65)':>23} {1 / 3:7.4f}", text)
        self.assertIn(f"{'pooled (overall)':>23} {2 / 5:7.4f}", text)

    def test_print_incidence_and_prevalence_prints_both(self):
        text = _printed(self.pop.print_outcome_incidence_prevalence, STROKE)
        self.assertIn("stroke incidence rate (first incidence only)", text)
        self.assertIn("stroke prevalence rate", text)


class TestFollowUpRateErrors(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_negative_wave(self):
        with self.assertRaises(RuntimeError):
            self.pop.get_outcome_incidence_rates_at_end_of_wave([STROKE], wave=-1)
        with self.assertRaises(RuntimeError):
            self.pop.get_outcome_incidence_rates_by_scd_and_modality_at_end_of_wave(
                [STROKE], wave=-1
            )

    def test_wave_beyond_the_simulation(self):
        with self.assertRaises(RuntimeError):
            self.pop.get_outcome_incidence_rates_at_end_of_wave([STROKE], wave=4)
        with self.assertRaises(RuntimeError):
            self.pop.get_outcome_incidence_rates_by_scd_and_modality_at_end_of_wave(
                [STROKE], wave=4
            )

    def test_rate_per_1000_person_years(self):
        # follow-up convention (prior outcomes do not exclude): events A, B, E; person-years
        # A 2, B 3, C 4, D 4, E 2, F 4 = 19
        self.assertAlmostEqual(
            1000 * 3 / 19, self.pop.get_outcome_incidence_rates_at_end_of_wave([STROKE], wave=3)
        )


class TestStandardizedRates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = PopulationFactory.get_nhanes_population(
            n=300, year=1999, personFilters=None, nhanesWeights=True
        )
        cls.pop.advance(3)
        cls.rates = cls.pop.get_cv_standardized_rates()

    def test_outcomes_and_groups(self):
        expected = [
            OutcomeType.MI,
            OutcomeType.STROKE,
            OutcomeType.DEATH,
            OutcomeType.CARDIOVASCULAR,
            OutcomeType.NONCARDIOVASCULAR,
            OutcomeType.DEMENTIA,
        ]
        self.assertEqual(expected, list(self.rates))
        for rates in self.rates.values():
            self.assertEqual(["all", "black", "white"], list(rates))

    def test_each_rate_is_the_standardized_incidence_of_its_group(self):
        pop, death = self.pop, OutcomeType.DEATH
        self.assertEqual(
            pop.calculate_mean_age_sex_standardized_incidence(death, 2016),
            self.rates[death]["all"],
        )
        self.assertEqual(
            pop.calculate_mean_age_sex_standardized_incidence(death, 2016, lambda y: y._black),
            self.rates[death]["black"],
        )
        self.assertEqual(
            pop.calculate_mean_age_sex_standardized_incidence(death, 2016, lambda y: y._white),
            self.rates[death]["white"],
        )

    def test_standardizing_to_all_ages_weighs_adults_less(self):
        # with adultsOnly=False the under-18 share of the standard population gets weight but has
        # no simulated events, so the rate can only be lower
        death = OutcomeType.DEATH
        allAges = self.pop.calculate_mean_age_sex_standardized_incidence(
            death, 2016, adultsOnly=False
        )
        self.assertGreaterEqual(allAges, 0)
        self.assertLessEqual(allAges, self.rates[death]["all"])

    def test_print_given_rates(self):
        rates = {OutcomeType.MI: {"all": 301.26, "black": 12.0, "white": 310.44}}
        text = _printed(self.pop.print_cv_standardized_rates, rates=rates)
        self.assertIn("standardized rates (per 100,000)    all        black      white", text)
        self.assertIn(f"{'mi':>30} {301.26:> 10.1f} {12.0:> 10.1f} {310.44:> 10.1f}", text)

    def test_print_computes_the_rates_when_not_given(self):
        text = _printed(self.pop.print_cv_standardized_rates)
        for outcome in ("mi", "stroke", "death", "cv", "noncv", "dementia"):
            self.assertIn(f"{outcome:>30} ", text)
        self.assertIn(f"{self.rates[OutcomeType.DEATH]['all']:> 10.1f}", text)


if __name__ == "__main__":
    unittest.main()
