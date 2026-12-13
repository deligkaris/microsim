import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from microsim_inputs.cohort import afib_prevalence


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


if __name__ == "__main__":
    unittest.main()
