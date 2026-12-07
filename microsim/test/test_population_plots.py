"""Population plotting functions: they must write their figures when given a folder."""

import contextlib
import io
import os
import tempfile
import unittest

import matplotlib.pyplot as plt

from microsim.outcomes.outcome import OutcomeType
from microsim.population.population_factory import PopulationFactory


class TestPopulationPlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._backend = plt.get_backend()
        plt.switch_backend("Agg")  # draw to files, never to a window
        cls.pop = PopulationFactory.get_nhanes_population(
            n=150, year=1999, personFilters=None, nhanesWeights=True
        )
        cls.pop.advance(3)
        cls.other = PopulationFactory.get_nhanes_population(
            n=150, year=1999, personFilters=None, nhanesWeights=True
        )

    @classmethod
    def tearDownClass(cls):
        plt.close("all")
        plt.switch_backend(cls._backend)

    def _png_sizes(self, folder):
        return {name: os.path.getsize(os.path.join(folder, name)) for name in os.listdir(folder)}

    def test_outcome_incidence_writes_two_figures(self):
        with tempfile.TemporaryDirectory() as folder:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.pop.plot_outcome_incidence(path=folder, outcomeType=OutcomeType.DEATH)
            sizes = self._png_sizes(folder)
        self.assertEqual({"outcome-incidence-rate.png", "outcome-cases-at-end.png"}, set(sizes))
        self.assertTrue(all(size > 1000 for size in sizes.values()))
        self.assertEqual(2, out.getvalue().count("exported results as PNG figures"))

    def test_vascular_risk_factors_writes_one_figure(self):
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                self.pop.plot_vascular_rfs_last_wave(self.other, path=folder)
            sizes = self._png_sizes(folder)
        self.assertEqual({"probabilities-for-all-rf.png"}, set(sizes))
        self.assertGreater(sizes["probabilities-for-all-rf.png"], 10000)

    def test_without_a_folder_the_figures_are_shown(self):
        shown = []
        original = plt.show
        plt.show = lambda *args, **kwargs: shown.append(1)
        try:
            self.pop.plot_outcome_incidence(outcomeType=OutcomeType.DEATH)
            self.pop.plot_vascular_rfs_last_wave(self.other)
        finally:
            plt.show = original
            plt.close("all")
        self.assertEqual(3, len(shown))


if __name__ == "__main__":
    unittest.main()
