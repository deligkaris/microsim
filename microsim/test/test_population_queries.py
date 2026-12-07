"""Population functions that collect a Person result over all people, plus counts, copies, blocks
and quintiles, on the six hand-built people of population_test_helpers.six_people."""

import unittest

import numpy as np

from microsim.outcomes.outcome import OutcomeType
from microsim.population.population import Population
from microsim.risk_factors.gender import NHANESGender
from microsim.test.population_test_helpers import (
    build_population,
    six_people,
    six_people_population,
)
from microsim.test.test_person_functions import _build_person, _cognition

STROKE, MI, DEATH, COGNITION = (
    OutcomeType.STROKE,
    OutcomeType.MI,
    OutcomeType.DEATH,
    OutcomeType.COGNITION,
)


class TestAgesAndFirstOutcomes(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_get_ages_is_every_person_year(self):
        ages = self.pop.get_ages()
        self.assertEqual(22, len(ages))  # 5 people x 4 years + E's 2
        self.assertEqual([60, 61, 62, 63], ages[:4])

    def test_first_incidence_at_risk_ages(self):
        ages = self.pop.get_first_incidence_at_risk_ages(STROKE)
        self.assertEqual(16, len(ages))  # A 2, B 0, C 4, D 4, E 2, F 4
        self.assertEqual([60, 61], ages[:2])
        self.assertNotIn(70, ages)

    def test_ages_with_outcome_are_in_simulation_events(self):
        self.assertEqual([61, 72, 81], self.pop.get_ages_with_outcome(STROKE))
        self.assertEqual([66], self.pop.get_ages_with_outcome(MI))

    def test_age_at_first_outcome_includes_recurrences_after_a_prior_event(self):
        self.assertEqual([61, 72, 81], self.pop.get_age_at_first_outcome(STROKE))

    def test_first_incidence_age_excludes_people_with_a_prior_event(self):
        self.assertEqual([61, 81], self.pop.get_first_incidence_age(STROKE))

    def test_min_age_of_first_outcomes_keeps_one_entry_per_person(self):
        self.assertEqual(
            [61, 72, 66, None, 81, None], self.pop.get_min_age_of_first_outcomes([STROKE, MI])
        )

    def test_min_wave_of_first_outcomes(self):
        self.assertEqual(
            [1, 2, None, None, 1, None], self.pop.get_min_wave_of_first_outcomes([STROKE])
        )

    def test_min_age_of_first_outcomes_or_last_age(self):
        self.assertEqual(
            [61, 72, 67, 53, 81, 69], self.pop.get_min_age_of_first_outcomes_or_last_age([STROKE])
        )


class TestOutcomeQueries(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_has_all_outcomes(self):
        self.assertEqual(
            [False, False, False, False, True, False], self.pop.has_all_outcomes([STROKE, DEATH])
        )

    def test_has_any_outcome_by_end_of_wave(self):
        self.assertEqual(
            [True, False, False, False, True, False],
            self.pop.has_any_outcome_by_end_of_wave([STROKE], wave=1),
        )
        self.assertEqual(
            [True, True, False, False, True, False],
            self.pop.has_any_outcome_by_end_of_wave([STROKE], wave=2),
        )

    def test_survival_info(self):
        info = self.pop.get_outcome_survival_info([STROKE], [lambda person: person._gender])
        male, female = NHANESGender.MALE, NHANESGender.FEMALE
        # [years to the first stroke or to the last year, had a stroke, covariate]
        expected = [[2, 1, male], [3, 1, female], [4, 0, male], [4, 0, female], [2, 1, male]]
        self.assertEqual(expected + [[4, 0, female]], info)

    def test_followup_person_years(self):
        self.assertEqual(
            [2, 3, 4, 4, 2, 4], self.pop.get_followup_person_years_by_end_of_wave([STROKE], wave=3)
        )
        self.assertEqual(
            [2, 2, 2, 2, 2, 2], self.pop.get_followup_person_years_by_end_of_wave([STROKE], wave=1)
        )


class TestCognitionQueries(unittest.TestCase):
    def setUp(self):
        people = six_people()
        for person in people:
            last = 40 if person._name == "A" else 49
            person._outcomes[COGNITION] += [
                _cognition(person._age[0], 50),
                _cognition(person._age[1], last),
            ]
        self.pop = build_population(people)

    def test_outcome_item_first_and_overall_change(self):
        self.assertEqual([50] * 6, self.pop.get_outcome_item_first(COGNITION, "gcp"))
        self.assertEqual(
            [-10, -1, -1, -1, -1, -1], self.pop.get_outcome_item_overall_change(COGNITION, "gcp")
        )

    def test_cognitive_impairment_is_the_person_result_for_everyone(self):
        expected = [person.has_cognitive_impairment() for person in self.pop._people]
        self.assertEqual([True, False, False, False, False, False], expected)
        self.assertEqual(expected, self.pop.has_cognitive_impairment())
        self.assertEqual(expected, self.pop.has_ci())


class TestCountsAndAttributes(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_counts(self):
        people = self.pop._people
        self.assertEqual(5, Population.get_alive_people_count(people))
        self.assertEqual(6, Population.get_unique_people_count(people))
        self.assertEqual(5, Population.get_unique_alive_people_count(people))

    def test_unique_counts_go_by_name(self):
        people = self.pop._people
        people.iloc[1]._name = "A"  # the same source person drawn twice
        self.assertEqual(5, Population.get_unique_people_count(people))
        self.assertEqual(4, Population.get_unique_alive_people_count(people))
        self.assertEqual(5, Population.get_alive_people_count(people))

    def test_attr_last_is_for_people_still_alive(self):
        self.assertEqual([100, 110, 120, 130, 150], self.pop.get_attr_last("sbp"))

    def test_people_attr_static(self):
        people = self.pop._people
        male, female = NHANESGender.MALE, NHANESGender.FEMALE
        self.assertEqual(
            [male, female, male, female, male, female],
            Population.get_people_attr_static(people, "gender", 0),
        )
        # E died during wave 1
        self.assertEqual(
            [male, female, male, female, female],
            Population.get_people_attr_static(people, "gender", 1),
        )

    def test_model_name_lists(self):
        self.assertIn("gender", self.pop._staticRiskFactors)
        self.assertIn("sbp", self.pop._dynamicRiskFactors)
        self.assertEqual({"statin", "antiHypertensiveCount"}, set(self.pop._defaultTreatments))


class TestCopyAndWorker(unittest.TestCase):
    def test_copy_of_a_baseline_population(self):
        pop = build_population([_build_person(age=50), _build_person(age=60)])
        popCopy = pop.copy()
        self.assertEqual(2, popCopy._n)
        self.assertEqual([50, 60], [person._age[0] for person in popCopy._people])
        self.assertIsNot(pop._people.iloc[0], popCopy._people.iloc[0])
        popCopy._people.iloc[0]._sbp.append(999)
        self.assertEqual([120], pop._people.iloc[0]._sbp)  # the original is untouched

    def test_copy_after_an_advance_is_refused(self):
        with self.assertRaises(RuntimeError):
            six_people_population().copy()

    def test_worker_advance_advances_and_returns_the_sub_population(self):
        from microsim.population.population_factory import PopulationFactory

        pop = PopulationFactory.get_nhanes_population(
            n=10, year=1999, personFilters=None, nhanesWeights=True
        )
        subPopulation = pop.get_sub_populations(1)[0]
        returned = Population.worker_advance(subPopulation, 2, None)
        self.assertIs(subPopulation, returned)
        self.assertEqual(1, returned._waveCompleted)
        # the first year uses the baseline values, the second appends one
        self.assertTrue(all(len(p._age) == 2 for p in returned._people if p.is_alive))

    def test_advance_refuses_a_worker_count_below_one(self):
        pop = build_population([_build_person()])
        with self.assertRaises(RuntimeError):
            pop.advance(1, nWorkers=0)


class TestBlocks(unittest.TestCase):
    def setUp(self):
        self.people = six_people_population()._people

    def test_categorical_blocks(self):
        blocks = Population.get_people_blocks(self.people, "gender")
        self.assertEqual({NHANESGender.MALE, NHANESGender.FEMALE}, set(blocks))
        self.assertEqual(["A", "C", "E"], [p._name for p in blocks[NHANESGender.MALE]])
        self.assertEqual(["B", "D", "F"], [p._name for p in blocks[NHANESGender.FEMALE]])

    def test_continuous_blocks(self):
        # sbp 100 to 150 in 2 blocks: up to 125 (the minimum included), then above 125 up to 150
        blocks = Population.get_people_blocks(self.people, "sbp", nBlocks=2)
        self.assertEqual(["A", "B", "C"], [p._name for p in blocks[0]])
        self.assertEqual(["D", "E", "F"], [p._name for p in blocks[1]])

    def test_everyone_is_in_exactly_one_continuous_block(self):
        blocks = Population.get_people_blocks_continuous(self.people, "sbp", nBlocks=10)
        self.assertEqual(10, len(blocks))
        self.assertEqual(6, sum(len(block) for block in blocks.values()))

    def test_unknown_block_factor(self):
        with self.assertRaises(RuntimeError):
            Population.get_people_blocks(self.people, "notARiskFactor")

    # BUG, reported, not fixed: afib, pvd and anyPhysicalActivity are listed as categorical block
    # factors but are stored as one value per year (a list), which cannot be a category: TypeError
    @unittest.expectedFailure
    def test_blocks_by_a_yes_no_risk_factor_that_changes_over_time(self):
        blocks = Population.get_people_blocks(self.people, "afib")
        self.assertEqual(6, sum(len(block) for block in blocks.values()))


class TestQuintiles(unittest.TestCase):
    def setUp(self):
        self.pop = six_people_population()

    def test_quintiles_of_an_array(self):
        quintiles = self.pop.get_quintiles(np.arange(1, 11))
        self.assertEqual([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], list(quintiles))

    def test_quintiles_of_a_list(self):
        quintiles = self.pop.get_quintiles(list(range(1, 11)))
        self.assertEqual([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], list(quintiles))


if __name__ == "__main__":
    unittest.main()
