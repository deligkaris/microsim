import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit

from microsim.calibration import (
    afib_prevalence_linear_predictor,
    afib_prevalence_reference,
    fit_afib_prevalence_shift,
)
from microsim.cohort import afib_prevalence
from microsim.common.data_loader import load_model_spec
from microsim.population.population_factory import PopulationFactory
from microsim.reference import GBD
from microsim.risk_factors.afib_model import AFibPrevalenceModel
from microsim.risk_factors.gender import NHANESGender
from microsim.validation import Validation


class TestCohortFit(unittest.TestCase):
    def _visits(self, n=60000):
        """Made-up visits with a known chance of AFib."""
        rng = np.random.default_rng(1)
        t = pd.DataFrame(
            {
                "age": rng.uniform(40, 90, n),
                "gender": rng.integers(1, 3, n).astype(float),
                "raceEthnicity": rng.integers(2, 6, n).astype(str),
                "smokingStatus": rng.integers(0, 3, n).astype(str),
                "antiHypertensiveCount": rng.integers(0, 3, n).astype(float),
                "bmi": rng.normal(28, 5, n),
                "sbp": rng.normal(125, 15, n),
                "dbp": rng.normal(72, 10, n),
                "studyname": rng.choice(["b'aric'", "b'mesa'"], n),
                "obsAfib": True,
            }
        )
        lp = -9 + 0.09 * t.age + 1.0 * (t.antiHypertensiveCount >= 1) - 0.3 * (t.gender - 1)
        t["afib"] = (rng.uniform(size=n) < expit(lp)) * 1.0
        return afib_prevalence.prevalence_visits(t)

    def test_fit_recovers_the_known_chances(self):
        visits = self._visits()
        fit = afib_prevalence.fit_afib_prevalence(visits)
        self.assertAlmostEqual(1.0, fit["beta"]["anyAntiHypertensive"], delta=0.12)
        spec = afib_prevalence.to_spec(fit)
        self.assertFalse(any(k.startswith("study_") for k in spec["coefficients"]))
        c = spec["coefficients"]
        for age, gender, onMedication in ((60, 1, 0), (75, 2, 1), (85, 1, 1)):
            lp = c["Intercept"] + c["gender"] * gender + c["anyAntiHypertensive"] * onMedication
            lp += (c["age"] + c["age#gender"] * gender) * age
            lp += (c["squareAge"] + c["squareAge#gender"] * gender) * age**2
            lp += c["raceEthnicity[T.3]"]  # a person of race 3 who never smoked
            truth = expit(-9 + 0.09 * age + 1.0 * onMedication - 0.3 * (gender - 1))
            self.assertAlmostEqual(truth, expit(lp), delta=0.25 * truth)
        # the fitted chances add up to the observed cases
        self.assertAlmostEqual(visits.hasAfib.sum(), fit["fitted"].sum(), delta=1e-4 * len(visits))


class TestShift(unittest.TestCase):
    def test_baked_shift_matches_fit(self):
        self.assertAlmostEqual(
            fit_afib_prevalence_shift(), AFibPrevalenceModel._interceptShift, delta=1e-3
        )

    def test_the_shift_matches_gbd_in_nhanes_2017(self):
        df = PopulationFactory.get_nhanesDf()
        df = df[(df["year"] == 2017) & (df["age"] >= 18)]
        w = df["WTINT2YR"].to_numpy(float)
        coefficients = load_model_spec("afibPrevalenceCohortModel")["coefficients"]
        lp = afib_prevalence_linear_predictor(coefficients, df)
        model = np.average(expit(lp + AFibPrevalenceModel._interceptShift), weights=w)
        gbd = np.average(afib_prevalence_reference(df["age"], df["gender"]), weights=w)
        self.assertAlmostEqual(gbd, model, delta=2e-5)

    def test_the_reference_is_the_gbd_share_of_the_gender_and_age_group(self):
        shares = GBD.prevalence["afib"]
        reference = afib_prevalence_reference([77, 80, 97, 25], [1, 2, 1, 2])
        expected = [shares["male"]["75-79"], shares["female"]["80-84"], shares["male"]["95+"], 0]
        np.testing.assert_allclose(expected, reference)


class TestAFibPrevalenceModel(unittest.TestCase):
    def test_a_person_gets_the_chance_of_the_spec_plus_the_shift(self):
        people = PopulationFactory.get_nhanes_population(n=300, year=2017)._people
        model = AFibPrevalenceModel()
        df = pd.DataFrame(
            {
                "age": [p._age[0] for p in people],
                "gender": [int(p._gender) for p in people],
                "raceEthnicity": [int(p._raceEthnicity) for p in people],
                "smokingStatus": [int(p._smokingStatus) for p in people],
                "antiHypertensiveCount": [p._antiHypertensiveCount[0] for p in people],
            }
        )
        coefficients = load_model_spec("afibPrevalenceCohortModel")["coefficients"]
        lp = afib_prevalence_linear_predictor(coefficients, df) + model._interceptShift
        expected = np.where(lp < -10, 0.0, expit(lp))  # the logistic class reads under -10 as 0
        np.testing.assert_allclose(
            expected, [model.get_risk_for_person(p) for p in people], rtol=1e-9, atol=1e-12
        )

    def test_the_draw_follows_the_chance(self):
        model = AFibPrevalenceModel()
        person = SimpleNamespace(
            _age=[82],
            _gender=NHANESGender.MALE,
            _raceEthnicity=3,
            _smokingStatus=0,
            _any_antiHypertensive=True,
        )
        chance = model.get_risk_for_person(person)
        self.assertTrue(0.15 < chance < 0.5)
        draws = []
        for seed in range(4000):
            person._rng = np.random.default_rng(seed)
            draws.append(model.estimate_next_risk(person))
        self.assertAlmostEqual(chance, np.mean(draws), delta=0.025)


class TestAfibValidation(unittest.TestCase):
    def test_baseline_and_incidence_tables(self):
        pop = PopulationFactory.get_nhanes_population(n=400, year=2017, nhanesWeights=True)
        columns = ["men, GBD 2019", "men, simulation", "women, GBD 2019", "women, simulation"]
        ages = ["18-39", "40-49", "50-59", "60-69", "70-79", "80+"]
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            atCreation = Validation.afib_prevalence_at_baseline(pop)
            pop.advance(2)
            incidence = Validation.afib_incidence(pop)
        for table in (atCreation, incidence):
            self.assertEqual(columns, list(table.columns))
            self.assertEqual(ages, list(table.index))
        # GBD: men 70-79 between the 70-74 and 75-79 shares, in percent
        shares = GBD.prevalence["afib"]["male"]
        gbd = atCreation.loc["70-79", "men, GBD 2019"]
        self.assertTrue(100 * shares["70-74"] <= gbd <= 100 * shares["75-79"])
        self.assertTrue((incidence.dropna() >= 0).all().all())
        self.assertIn("when the population is created", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
