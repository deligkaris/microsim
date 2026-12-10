import contextlib
import io
import unittest

from microsim.reference import Burke2024, Kantor2015
from microsim.validation import Validation


class TestBaselineReport(unittest.TestCase):
    def test_treatment_rows_are_printed(self):
        metrics = {name: 1.0 for name in Burke2024.baseline2013Hypertension}
        metrics.update({"anti-hypertensive use (%)": 23.4, "statin use (%)": 12.3})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Validation.print_baseline_pop_with_burke2024(
                {"2007": metrics, "2013Hypertension": metrics}
            )
        lines = out.getvalue().splitlines()
        bp = [line.split() for line in lines if line.startswith("anti-hypertensive use")]
        statin = [line.split() for line in lines if line.startswith("statin use")]
        # 2007 next to Kantor2015, then 2013 hypertension with no published BP drug value
        self.assertEqual([["26.0", "23.4"], ["-", "23.4"]], [row[-2:] for row in bp])
        self.assertEqual([["15.0", "12.3"], ["41.0", "12.3"]], [row[-2:] for row in statin])
        self.assertEqual(26.0, Kantor2015.baseline2007["anti-hypertensive use (%)"])


if __name__ == "__main__":
    unittest.main()
