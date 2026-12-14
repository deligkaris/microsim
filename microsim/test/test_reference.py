import unittest

from microsim import reference
from microsim.reference import GBD, AFibPublished, Burke2024, Kantor2015, Rosinger2017
from microsim.reference.gbd_files import read_results_tool_export

# the name of each cause in the GBD file
CAUSES = {
    "cv": "Cardiovascular diseases",
    "stroke": "Stroke",
    "ischemicHeartDisease": "Ischemic heart disease",
    "afib": "Atrial fibrillation and flutter",
    "dementia": "Alzheimer's disease and other dementias",
    "epilepsy": "Idiopathic epilepsy",
    "parkinsonsDisease": "Parkinson's disease",
    "multipleSclerosis": "Multiple sclerosis",
    "motorNeuronDisease": "Motor neuron disease",
    "headacheDisorders": "Headache disorders",
}


class TestReference(unittest.TestCase):
    def test_gbd_tables_are_shares_by_sex_and_age_group(self):
        for tables in (GBD.prevalence, GBD.incidence):
            self.assertEqual(set(CAUSES), set(tables))
            for name, table in tables.items():
                self.assertEqual({"male", "female"}, set(table))
                for byAge in table.values():
                    self.assertEqual(17, len(byAge))  # 15-19 to 95+
                    for ageGroup, value in byAge.items():
                        self.assertRegex(ageGroup, r"^\d\d(-\d\d|\+)$", name)
                        self.assertTrue(0 <= value < 1, (name, ageGroup))

    def test_gbd_afib_rises_with_age(self):
        for sex, at80 in (("male", 0.196), ("female", 0.141)):
            afib = GBD.prevalence["afib"][sex]
            self.assertEqual(0, afib["20-24"])
            self.assertLess(afib["50-54"], afib["70-74"])
            self.assertAlmostEqual(at80, afib["80-84"], delta=0.001)
        # new cases per person per year: under 1% at every age, men above women
        incidence = GBD.incidence["afib"]
        self.assertLess(max(incidence["male"].values()), 0.01)
        self.assertGreater(incidence["male"]["70-74"], incidence["female"]["70-74"])

    def test_typed_figures_equal_the_gbd_file(self):
        # the file is not in the repository (IHME's terms); the check runs where it is
        rows = read_results_tool_export()
        if rows is None:
            self.skipTest("the GBD file is not in reference/gbd_files/")
        self.assertEqual([2019], rows.year.unique().tolist())
        for measure, tables in (("prevalence", GBD.prevalence), ("incidence", GBD.incidence)):
            for key, table in tables.items():
                ofCause = rows[(rows.cause == CAUSES[key]) & (rows.measure == measure)]
                for sex, byAge in table.items():
                    fromFile = ofCause[ofCause.sex == sex].set_index("age").rate
                    for ageGroup, share in byAge.items():
                        # typed to 0.01 per 100,000
                        self.assertAlmostEqual(
                            fromFile[ageGroup] / 100000, share, delta=6e-8, msg=(key, sex)
                        )

    def test_a_gbd_file_that_is_not_there_reads_as_none(self):
        self.assertIsNone(read_results_tool_export("no-such-file.csv"))

    def test_every_class_is_exported(self):
        self.assertEqual(
            {"GBD", "AFibPublished", "Burke2024", "Kantor2015", "Rosinger2017"},
            set(reference.__all__),
        )
        self.assertEqual(26.0, Kantor2015.baseline2007["anti-hypertensive use (%)"])
        self.assertEqual((123, 97), Rosinger2017.lipidTrends["triglycerides (geometric mean)"])
        self.assertEqual(45.9, Burke2024.baseline2007["age, years (mean)"])
        self.assertEqual(9.0, AFibPublished.byAgeGroup[(80, 200)])


if __name__ == "__main__":
    unittest.main()
