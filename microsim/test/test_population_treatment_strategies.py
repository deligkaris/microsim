"""Population treatment strategy queries and distributions. People who died are left out of all of
them. On the six hand-built people of population_test_helpers.six_people (E is dead):
A  in the BP strategy, 2 medications added      B  in the BP strategy, just begun, none added yet
C  in no strategy                               D  in the statin strategy, 1 medication added
F  BP strategy ended"""

import contextlib
import io
import unittest

from microsim.population.population_factory import PopulationFactory
from microsim.test.population_test_helpers import six_people_population
from microsim.treatment_strategies.treatment_strategies import (
    TreatmentStrategiesType,
    TreatmentStrategyStatus,
)

BP, STATIN = TreatmentStrategiesType.BP.value, TreatmentStrategiesType.STATIN.value
BEGIN, MAINTAIN, END = (
    TreatmentStrategyStatus.BEGIN,
    TreatmentStrategyStatus.MAINTAIN,
    TreatmentStrategyStatus.END,
)


def _printed(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args, **kwargs)
    return out.getvalue()


def _population():
    pop = six_people_population()
    a, b, c, d, e, f = pop._people
    a._treatmentStrategies[BP] = {"status": MAINTAIN, "bpMedsAdded": 2}
    b._treatmentStrategies[BP] = {"status": BEGIN}
    d._treatmentStrategies[STATIN] = {"status": MAINTAIN, "statinMedsAdded": 1}
    e._treatmentStrategies[BP] = {"status": MAINTAIN, "bpMedsAdded": 3}  # dead: never reported
    f._treatmentStrategies[BP] = {"status": END}
    return pop


class TestTreatmentStrategyQueries(unittest.TestCase):
    """Results are in the order A, B, C, D, F."""

    def setUp(self):
        self.pop = _population()

    def test_is_in_treatment_strategy(self):
        self.assertEqual([True, True, False, False, False], self.pop.is_in_treatment_strategy(BP))
        self.assertEqual(
            [False, False, False, True, False], self.pop.is_in_treatment_strategy(STATIN)
        )

    def test_is_in_any_treatment_strategy(self):
        self.assertEqual([True, True, False, True, False], self.pop.is_in_any_treatment_strategy())

    def test_strategies_with_participation(self):
        self.assertEqual(
            [[BP], [BP], [], [STATIN], []], self.pop.get_treatment_strategies_with_participation()
        )

    def test_has_meds_added_is_none_outside_the_strategy(self):
        self.assertEqual([True, False, None, None, None], self.pop.has_meds_added(BP))

    def test_strategies_with_meds_added(self):
        self.assertEqual(
            [[BP], [], [], [STATIN], []], self.pop.get_treatment_strategies_with_meds_added()
        )
        self.assertEqual(
            {BP, STATIN}, self.pop.get_population_set_of_treatment_strategies_with_meds_added()
        )

    def test_meds_added(self):
        self.assertEqual([2, 0, 0, 0, 0], self.pop.get_meds_added(BP))
        self.assertEqual([0, 0, 0, 1, 0], self.pop.get_meds_added(STATIN))


class TestTreatmentStrategyDistributions(unittest.TestCase):
    def _everyone_in_bp(self):
        pop = _population()
        for person, medsAdded in zip(pop._people, [2, 0, 1, 2, 3, 0]):
            person._treatmentStrategies = {
                tst.value: {"status": None} for tst in TreatmentStrategiesType
            }
            person._treatmentStrategies[BP] = {"status": MAINTAIN, "bpMedsAdded": medsAdded}
        return pop

    def test_distributions_when_everyone_alive_is_in_a_strategy(self):
        distributions = self._everyone_in_bp().get_treatment_strategy_distributions()
        # alive: A 2, B 0, C 1, D 2, F 0
        self.assertEqual({0: 0.4, 1: 0.2, 2: 0.4}, distributions["bpMedsAdded"])
        self.assertEqual({0: 0.4, 1: 0.6}, distributions["anyMedsAdded"])
        self.assertEqual(["bpMedsAdded", "anyMedsAdded"], list(distributions))

    def test_print_shows_the_distributions(self):
        text = _printed(self._everyone_in_bp().print_lastyear_treatment_strategy_distributions)
        self.assertIn(f"{'bpMedsAdded':>23}\n", text)
        self.assertIn(f"{2:>23} {0.4: 6.2f}", text)
        self.assertIn(f"{'anyMedsAdded':>23}\n", text)
        self.assertIn(f"{1:>23} {0.6: 6.2f}", text)

    def test_distributions_need_everyone_alive_in_a_strategy(self):
        # by design: the function is used on populations where every person is in a treatment
        # strategy; a person in none has no answer to "any medications added?" and it stops
        with self.assertRaises(TypeError):
            _population().get_treatment_strategy_distributions()


class TestTreatmentStrategyDistributionsByRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = PopulationFactory.get_nhanes_population(
            n=100, year=1999, personFilters=None, nhanesWeights=True
        )
        cls.pop.advance(1)
        for i, person in enumerate(cls.pop._people):
            person._treatmentStrategies[BP] = {"status": MAINTAIN, "bpMedsAdded": i % 6}
        cls.distributions = cls.pop.get_treatment_strategy_distributions_by_risk(wmhSpecific=False)

    def test_one_table_per_strategy_with_meds_added(self):
        self.assertEqual(["bpMedsAdded"], list(self.distributions))

    def test_five_risk_quintiles(self):
        self.assertEqual([1, 2, 3, 4, 5], [int(q) for q in self.distributions["bpMedsAdded"]])

    def test_each_quintile_has_the_shares_with_0_1_2_3_4_and_more_medications(self):
        for shares in self.distributions["bpMedsAdded"].values():
            self.assertEqual(6, len(shares))
            self.assertAlmostEqual(1.0, sum(shares))

    def test_shares_average_to_the_population_shares(self):
        alive = [person for person in self.pop._people if person.is_alive]
        medsAdded = [person.get_meds_added(BP) for person in alive]
        quintiles = self.pop.get_quintiles([self.pop_cv_risk(person) for person in alive])
        for quintile, shares in self.distributions["bpMedsAdded"].items():
            inQuintile = [m for m, q in zip(medsAdded, quintiles) if q == quintile]
            self.assertAlmostEqual(sum(m == 0 for m in inQuintile) / len(inQuintile), shares[0])
            self.assertAlmostEqual(sum(m > 4 for m in inQuintile) / len(inQuintile), shares[5])

    @staticmethod
    def pop_cv_risk(person):
        from microsim.outcomes.cv_model_repository import CVModelRepository

        model = CVModelRepository(wmhSpecific=False).select_outcome_model_for_person(person)
        return model.get_risk_for_person(person, years=10)

    def test_print_shows_the_table(self):
        text = _printed(
            self.pop.print_lastyear_treatment_strategy_distributions_by_risk, wmhSpecific=False
        )
        self.assertIn("proportions in each quintile", text)
        self.assertIn("bpMedsAdded", text)
        self.assertIn("CV risk quintile      0       1       2       3       4      >4 ", text)
        first = self.distributions["bpMedsAdded"][1]
        self.assertIn("".join(f"{share:> 7.2f} " for share in first), text)


if __name__ == "__main__":
    unittest.main()
