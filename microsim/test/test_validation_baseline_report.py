import contextlib
import io
import unittest

from microsim.outcomes.outcome import OutcomeType
from microsim.reference import GBD, Burke2024, Kantor2015
from microsim.validation import Validation


class TestBaselineReport(unittest.TestCase):
    def test_treatment_rows_are_printed(self):
        metrics = {name: 1.0 for name in Burke2024.baseline2013Hypertension}
        metrics.update({"anti-hypertensive use (%)": 23.4, "statin use (%)": 12.3})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation._print_baseline_vs_published("2007", metrics)
            Validation._print_baseline_vs_published("2013Hypertension", metrics)
            Validation._print_sources(Burke_2024=Burke2024, Kantor_2015=Kantor2015)
        lines = out.getvalue().splitlines()
        bp = [line.split() for line in lines if line.startswith("anti-hypertensive use")]
        statin = [line.split() for line in lines if line.startswith("statin use")]
        # 2007 next to Kantor2015, then 2013 hypertension with no published BP drug value
        self.assertEqual([["26.0", "23.4"], ["-", "23.4"]], [row[-2:] for row in bp])
        self.assertEqual([["15.0", "12.3"], ["41.0", "12.3"]], [row[-2:] for row in statin])
        self.assertEqual(26.0, Kantor2015.baseline2007["anti-hypertensive use (%)"])
        # the sources named in the column headers are spelled out
        self.assertIn(f"Burke 2024: {Burke2024.citation}.", lines)
        self.assertIn(f"Kantor 2015: {Kantor2015.citation}.", lines)

    def test_gbd_source_is_spelled_out(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation._print_sources(GBD_2019=GBD)
        self.assertIn(f"GBD 2019: {GBD.citation}.", out.getvalue().splitlines())

    def test_treatment_effects_sit_next_to_the_meta_analysis(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation._print_treatment_effects_vs_published({"strokeRR": 0.81, "miRR": 0.92})
        lines = [line.split() for line in out.getvalue().splitlines()]
        stroke = next(line for line in lines if line[:2] == ["stroke", "RR,"])
        published = Burke2024.treatmentEffects["stroke RR, 1 BP medication added"]
        self.assertEqual([f"{published:.2f}", "0.81"], stroke[-2:])

    def test_lipid_trend_note_quotes_the_published_falls(self):
        note = Validation._lipid_trend_note()
        for text in ("total cholesterol (mean) 204 to 189", "LDL (mean) 126 to 111", "97"):
            self.assertIn(text, note)


class TestEventRatesNextToPublished(unittest.TestCase):
    def test_published_rates_sit_next_to_the_simulated_ones(self):
        rates = {
            outcomeType: {"all": 300.0, "black": 280.0, "white": 310.0}
            for outcomeType in (OutcomeType.MI, OutcomeType.DEATH, OutcomeType.DEMENTIA)
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation._print_cv_rates_vs_published(rates)
        rows = {line.split()[0]: line.split()[1:] for line in out.getvalue().splitlines()[2:]}
        simulated = ["300.0", "280.0", "310.0"]
        # MI: a range for all, values for black and white; death: all only; dementia: none
        self.assertEqual(simulated + ["208.0-284.0", "189.0", "199.0"], rows["mi"])
        self.assertEqual(simulated + ["729.0", "-", "-"], rows["death"])
        self.assertEqual(simulated + ["-", "-", "-"], rows["dementia"])
        self.assertEqual(set(Burke2024.cvIncidence), set(Validation._PUBLISHED_CV_RATES.values()))


if __name__ == "__main__":
    unittest.main()
