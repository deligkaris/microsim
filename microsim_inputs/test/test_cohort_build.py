import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy.stats import norm

from microsim_inputs.cohort import checks, corrections, fit, load
from microsim.population.population_factory import PopulationFactory
from microsim.regression_models.probit_risk_factor_model import ProbitRiskFactorModel
from microsim.regression_models.regression_model import RegressionModel
from microsim.risk_factors.cohort_inputs import COHORT_INPUTS
from microsim.validation import Validation


def _people(n, rng):
    """Made-up people with the fixed terms every model has."""
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "gender": rng.integers(1, 3, n).astype(float),
            "smokingStatus": rng.integers(0, 3, n).astype(str),
            "raceEthnicity": rng.integers(2, 6, n).astype(str),
            "study": rng.choice(["aric", "mesa"], n),
            "startAge": rng.uniform(40, 60, n),
        }
    )


def _visits(people, rng, step, start, name, years=13):
    """Every person simulated year by year with step(value, people, age), seen at visits 1 to 4
    years apart. Returns the table buildPairs reads."""
    value, rows, nextVisit = start.copy(), [], np.zeros(len(people), dtype=int)
    for year in range(years):
        seen = nextVisit == year
        rows.append(people[seen].assign(age=people.startAge[seen] + year, value=value[seen]))
        nextVisit[seen] += rng.integers(1, 5, seen.sum())
        value = step(value, people, people.startAge.to_numpy() + year + 1)
    d = pd.concat(rows).sort_values(["id", "age"]).reset_index(drop=True)
    d[fit.lagName(name)] = d.value
    d[fit.meanName(name)] = (
        d.value.groupby(d.id).expanding().mean().reset_index(level=0, drop=True)
    )
    d["obs" + fit.cap(name)] = True
    return d


class TestPairs(unittest.TestCase):
    def test_pairs_use_measured_visits_and_whole_yearly_steps(self):
        d = pd.DataFrame(
            {
                "id": [1, 1, 1, 1, 2, 2],
                "age": [50.0, 51.0, 53.6, 70.0, 40.0, 40.1],
                "lagBmi": [25.0, 26.0, 27.0, 28.0, 30.0, 31.0],
                "obsBmi": [True, False, True, True, True, True],
            }
        )
        p = fit.buildPairs(d, "bmi")
        # person 1: 50 -> 53.6 (the imputed visit is skipped), 53.6 -> 70 is over 10 years;
        # person 2: 0.1 years apart is under the shortest gap
        self.assertEqual([(25.0, 27.0)], list(zip(p.lagBmi, p.yEnd)))
        self.assertEqual([4], p.n.tolist())


class TestFits(unittest.TestCase):
    def test_fitAR_recovers_the_yearly_step_from_mixed_gaps(self):
        rng = np.random.default_rng(1)
        people = _people(4000, rng)

        def step(value, people, age):
            target = 26 + 1.5 * people.gender.to_numpy() + 0.05 * age
            return 0.8 * value + 0.2 * target + rng.normal(0, 1.0, len(value))

        d = _visits(people, rng, step, rng.normal(30, 3, len(people)), "bmi")
        result = fit.fitAR(fit.buildPairs(d, "bmi"), "bmi", [], verbose=False)
        self.assertAlmostEqual(0.8, result["rho"], delta=0.02)
        self.assertAlmostEqual(1.0, result["sigma"], delta=0.05)
        self.assertAlmostEqual(0.05, result["beta"]["age"], delta=0.02)
        spec = fit.toSpec(result, "bmi")
        self.assertEqual(result["rho"], spec["coefficients"]["lagBmi"])
        self.assertAlmostEqual(
            (1 - result["rho"]) * result["beta"]["gender"], spec["coefficients"]["gender"]
        )
        self.assertFalse(any(k.startswith("study_") for k in spec["coefficients"]))

    def test_fitProbitChain_recovers_the_yearly_chain(self):
        rng = np.random.default_rng(2)
        people = _people(6000, rng)

        def step(value, people, age):
            return (rng.uniform(size=len(value)) < norm.cdf(-1.5 + 2.5 * value)) * 1.0

        d = _visits(people, rng, step, (rng.uniform(size=len(people)) < 0.3) * 1.0, "statin")
        result = fit.fitProbitChain(fit.buildPairs(d, "statin"), "statin", [], verbose=False)
        self.assertTrue(result["converged"])
        self.assertAlmostEqual(2.5, result["beta"]["lagStatin"], delta=0.15)
        intercept = result["beta"]["Intercept"] + 1.5 * result["beta"]["gender"]
        intercept += 50 * result["beta"]["age"] + 0.5 * result["beta"]["study_mesa"]
        self.assertAlmostEqual(-1.5, intercept, delta=0.3)

    def test_onset_chain_recovers_a_chance_that_depends_on_age_and_gender(self):
        rng = np.random.default_rng(4)
        people = _people(12000, rng)
        people["startAge"] = rng.uniform(45, 85, len(people))

        def chance(age, gender):  # steeper with age for women (gender 2), flatter above 75
            return norm.cdf(
                -2.6 + (0.02 + 0.01 * gender) * (age - 60) - 0.02 * np.clip(age - 75, 0, None)
            )

        def step(value, people, age):  # permanent once on
            new = rng.uniform(size=len(value)) < chance(age - 1, people.gender.to_numpy())
            return np.maximum(value, new) * 1.0

        d = _visits(people, rng, step, np.zeros(len(people)), "afib")
        p = fit.buildPairs(d, "afib")
        p = p[p.lagAfib == 0].reset_index(drop=True)
        result = fit.fitOnsetChain(p, "afib", [75], byGender=True)
        self.assertTrue(result["converged"])
        b = result["beta"]
        self.assertNotIn("lagAfib", b)  # no stay-on coefficient is estimated
        self.assertNotIn("meanLagAfib", b)
        for age, gender in ((55, 1), (70, 2), (85, 2)):
            score = b["Intercept"] + gender * b["gender"] + 0.5 * b["study_mesa"]
            score += (b["age"] + gender * b["age#gender"]) * age
            score += (b["after75Age"] + gender * b["after75Age#gender"]) * max(age - 75, 0)
            self.assertAlmostEqual(chance(age, gender), norm.cdf(score), delta=0.012)

    def test_fitCountChain_recovers_the_rounded_count_rule(self):
        rng = np.random.default_rng(3)
        people = _people(2500, rng)
        name = "antiHypertensiveCount"

        def step(value, people, age):
            return np.maximum(0, np.round(0.3 + 0.8 * value + rng.normal(0, 0.5, len(value))))

        d = _visits(people, rng, step, rng.integers(0, 3, len(people)) * 1.0, name)
        result = fit.fitCountChain(fit.buildPairs(d, name), name, [], verbose=False)
        self.assertAlmostEqual(0.8, result["beta"]["lag" + fit.cap(name)], delta=0.1)
        self.assertAlmostEqual(0.5, result["sigma"], delta=0.1)
        spec = fit.countToSpec(result, name)
        self.assertEqual(result["sigma"], spec["residual_standard_deviation"])


class TestLoad(unittest.TestCase):
    def test_missing_files_stop_with_a_clear_message(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(
                FileNotFoundError, "combinedCohort.dta, meds.dta not found"
            ):
                load.read_files(folder)

    def test_drugs_are_joined_on_person_day_and_visit_number(self):
        visits = pd.DataFrame(
            {
                "newid": ["b'a1'", "b'a1'", "b'a2'"],
                "daysfromvisit1": [0, 400, 0],
                "visitno": [1, 2, 1],
                "visitcounter": [1, 2, 1],
                **{c: 0 for c in ["afibinc", "hxafib", "afibslfrep", "ttoafib", "afibdt", "afib"]},
            }
        )
        meds = pd.DataFrame(
            {
                "newid": ["a1", "a1", "a1", "a2"],
                "daysfromvisit1": [400, 400, 0, 5],
                "visitno": [2, 2, 1, 1],
                "visitcounter": [9, 9, 8, 7],  # numbered differently: not used by the join
                "antiHypertensiveCount": [2.0, 2.0, 0.0, 3.0],
                "statin": [1.0, 1.0, 0.0, 1.0],
                "afib": [0, 0, 0, 1],
            }
        )
        joined = load.join_medication(visits, meds)
        self.assertEqual(3, len(joined))  # the duplicated key adds no row
        self.assertEqual([0.0, 2.0], joined.antiHypertensiveCount[:2].tolist())
        self.assertTrue(np.isnan(joined.antiHypertensiveCount[2]))  # another day: no match
        self.assertEqual([1, 2, 1], joined.visitcounter.tolist())

    def test_drug_classes_are_reconciled_with_the_yes_no_answers(self):
        t = pd.DataFrame(
            {
                "studyname": ["b'aric'", "b'aric'", "b'cardia'", "b'cardia'", "b'aric'"],
                "htntx": [0, 1, 0, 0, 1],
                "antiHypertensiveCount": [np.nan, 0.0, 0.0, 0.0, 2.0],
                "choltx": [0, 1, 1, np.nan, np.nan],
                "statin": [np.nan, np.nan, 0.0, 0.0, 1.0],
            }
        )
        t = load.clean_medication(t)
        # untreated -> 0; says treated with no class recorded -> unknown
        self.assertEqual(0, t.antiHypertensiveCount[0])
        self.assertTrue(np.isnan(t.antiHypertensiveCount[1]))
        self.assertEqual(2, t.antiHypertensiveCount[4])
        # no cholesterol drug -> no statin; CARDIA takes the yes/no answer
        self.assertEqual([0, 1, 0, 1], [t.statin[0], t.statin[2], t.statin[3], t.statin[4]])
        self.assertTrue(np.isnan(t.statin[1]))  # not CARDIA: the yes/no answer is not used


class TestAfibSpecInMicrosim(unittest.TestCase):
    def test_afib_is_permanent_and_starts_at_the_yearly_chance(self):
        # the form of the exported AFib spec: Phi(Intercept - 0.5) is the yearly chance, 20% here
        co = {"Intercept": 0.5 + norm.ppf(0.2), "age": 0.0, "gender": 0.0, "lagAfib": fit.STAYS_ON}
        model = ProbitRiskFactorModel(RegressionModel(**fit.asSpec(co, 1.0)), COHORT_INPUTS)
        people = PopulationFactory.get_nhanes_population(n=2000, year=1999)._people
        for person in people:
            person._afib = [True]
        self.assertTrue(all(model.estimate_next_risk(person) for person in people))
        for person in people:
            person._afib = [False]
        share = np.mean([model.estimate_next_risk(person) for person in people])
        self.assertAlmostEqual(0.2, share, delta=0.04)


class TestValidationEntry(unittest.TestCase):
    def test_cohort_data_stops_clearly_without_the_files(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                Validation.cohort_data(folder)

    def test_cohort_data_runs_every_check_and_no_fit(self):
        with mock.patch("microsim_inputs.cohort.build.build") as build:
            Validation.cohort_data("~/somewhere")
        build.assert_called_once_with(
            os.path.expanduser("~/somewhere"), checksOnly="imputed", allChecks=False
        )
        with mock.patch("microsim_inputs.cohort.build.build") as build:
            Validation.cohort_data("~/somewhere", allChecks=True)
        self.assertTrue(build.call_args.kwargs["allChecks"])


class TestCorrections(unittest.TestCase):
    def test_random_zero_is_subtracted_in_early_aric_and_cardia(self):
        cols = ["sbp", "dbp", "sbp1", "sbp2", "sbp3", "dbp1", "dbp2", "dbp3", "sbpavg", "dbpavg"]
        t = pd.DataFrame(
            {
                "studyname": ["b'aric'", "b'aric'", "b'cardia'", "b'mesa'"],
                "daysfromvisit1": [0, 21 * 365, 17 * 365, 0],
                **{c: [140.0, 140.0, 140.0, 140.0] for c in cols},
            }
        )
        t = corrections.correct_random_zero_aric_cardia(t)
        self.assertEqual([120.0, 140.0, 120.0, 140.0], t.sbp.tolist())
        self.assertEqual([120.0, 140.0, 120.0, 140.0], t.dbpavg.tolist())

    def test_chs_first_readings_are_brought_to_the_corrected_average(self):
        t = pd.DataFrame(
            {
                "studyname": ["b'chs'", "b'chs'"],
                "daysfromvisit1": [0, 3 * 365],
                "sbpavg": [120, 120],
                "sbp1": [134, 134],
                "sbp2": [136, 136],
            }
        )
        t = corrections.correct_chs_first_sbp(t)
        self.assertEqual([119.0, 134.0], t.sbp1.tolist())
        self.assertEqual([121.0, 136.0], t.sbp2.tolist())

    def test_fos_gender_is_reversed(self):
        t = pd.DataFrame(
            {
                "studyname": ["b'fos'", "b'fos'", "b'aric'"],
                "female0": [0, 1, 1],
                "female": [0, 1, 1],
            }
        )
        self.assertEqual([1, 0, 1], corrections.reverse_fos_gender(t).female0.tolist())

    def test_aric_creatinine_is_recalibrated_by_visit(self):
        t = pd.DataFrame(
            {
                "studyname": ["b'aric'", "b'aric'", "b'aric'", "b'mesa'", "b'aric'"],
                "visitno": [1, 4, 5, 1, 1],
                "creatin": [1.24, 0.82, 1.0, 1.0, 0.3],
            }
        )
        t = corrections.correct_aric_creatinine(t)
        np.testing.assert_allclose([0.95, 0.95, 1.0, 1.0], t.creatin[:4])
        self.assertTrue(np.isnan(t.creatin[4]))  # impossible value

    def test_smoking_status_is_filled_from_the_other_visits(self):
        t = pd.DataFrame(
            {
                "studyname": ["b'aric'"] * 7,
                "newid": ["a", "a", "a", "b", "b", "c", "c"],
                "daysfromvisit1": [0, 1, 2, 0, 1, 0, 1],
                "smokestatus": [2, np.nan, np.nan, np.nan, 0, np.nan, np.nan],
                "smoke": [1, 0, 1, np.nan, 0, np.nan, np.nan],
            }
        )
        t = corrections.fill_smoking_status(t)
        # a: current, then not smoking -> former, then smoking again -> current
        # b: blank before a 'never' -> never; c: nothing known -> stays blank
        self.assertEqual([2, 1, 2, 0, 0], t.smokestatus[:5].tolist())
        self.assertTrue(t.smokestatus[5:].isna().all())
        self.assertEqual(2, corrections.smoking_blanks(t)["aric"])

    def test_alcohol_is_converted_to_drinks(self):
        t = pd.DataFrame(
            {"studyname": ["b'aric'", "b'cardia'", "b'mesa'"], "alcoholPerWeek": [28.0, 34.4, 3.0]}
        )
        t = corrections.convert_alcohol_units(t)
        np.testing.assert_allclose([2.0, 2.0, 3.0], t.alcoholDrinksPerWeek)
        self.assertNotIn("alcoholPerWeek", t)

    def test_values_outside_the_limits_become_missing(self):
        cols = ["bmi", "cholhdl", "cholldl", "glucosef", "hba1c", "waistcm", "creatin"]
        ok = dict(zip(cols, [25.0, 50.0, 100.0, 90.0, 5.5, 90.0, 1.0]))
        t = pd.DataFrame([ok, {**ok, "bmi": 5.0, "creatin": 8.0}, ok])
        t["age0"], t["daysfromvisit1"] = [50, 50, 15], [0, 0, 365]
        t = corrections.apply_limits_and_ages(t)
        self.assertEqual(2, len(t))  # the 16 year old visit is dropped
        self.assertTrue(np.isnan(t.bmi[1]) and np.isnan(t.creatin[1]))
        self.assertEqual(50.0, t.cholhdl[1])


class TestReport(unittest.TestCase):
    def test_before_and_after_are_side_by_side(self):
        before = pd.DataFrame({"n": [5, 6]}, index=["a", "b"])
        after = pd.DataFrame({"n": [5]}, index=["a"])  # the correction dropped row b
        both = checks.side_by_side(before, after)
        self.assertEqual([("before", "n"), ("after", "n")], both.columns.tolist())
        self.assertEqual(5, both.loc["a", ("after", "n")])
        self.assertTrue(np.isnan(both.loc["b", ("after", "n")]))
        counts = checks.side_by_side(pd.Series({"men": 2}), pd.Series({"men": 3}))
        self.assertEqual([2, 3], counts.loc["men"].tolist())

    def test_report_prints_each_part_and_writes_one_page(self):
        with tempfile.TemporaryDirectory() as folder:
            plot = os.path.join(folder, "plot.png")
            fig, ax = checks.plt.subplots()
            ax.plot([0, 1], [0, 1])
            fig.savefig(plot)
            checks.plt.close(fig)
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                report = checks.Report("Checks")
                report.section("FOS gender map", "    The coding is reversed.\n    Second line.")
                report.table("people by sex", pd.DataFrame({"before": [1], "after": [2]}))
                report.note("enrolled: 3")
                report.note("")  # nothing printed for an empty note
                report.plot("by age", plot)
                report.write(folder)
            page = open(os.path.join(folder, "report.html")).read()
            saved = open(os.path.join(folder, "report.txt")).read()
        text = printed.getvalue()
        for part in ["FOS gender map", "The coding is reversed.", "people by sex", "enrolled: 3"]:
            self.assertIn(part, text)
            self.assertIn(part, page)
        self.assertIn("<table", page)
        self.assertIn("data:image/png;base64,", page)  # the plot is inside the page
        # the text file holds what was printed, and the commands to open both are shown last
        self.assertTrue(text.startswith(saved))
        self.assertIn("less ", text[len(saved) :])
        self.assertIn("report.html", text[len(saved) :])


class TestChecks(unittest.TestCase):
    def test_a_check_gives_the_same_kind_of_table_before_and_after(self):
        t = pd.DataFrame(
            {
                "studyname": ["b'chs'"] * 4,
                "newid": ["a", "b", "a", "b"],
                "daysfromvisit1": [0, 0, 365, 365],
                "sbpavg": [120, 130, 122, 128],
                "sbp1": [134, 146, 136, 142],
                "sbp2": [136, 144, 138, 144],
            }
        )
        before = checks.chs_reading_gap(t)
        after = checks.chs_reading_gap(corrections.correct_chs_first_sbp(t))
        self.assertEqual([15.0, 15.0], before["mean gap"].tolist())
        self.assertEqual([0.0, 0.0], after["mean gap"].tolist())
        self.assertEqual([2, 2], after.visits.tolist())
        self.assertNotIn("newid", after.reset_index().columns)  # a summary, no person in it


if __name__ == "__main__":
    unittest.main()
