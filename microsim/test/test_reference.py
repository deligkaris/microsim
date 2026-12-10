import re
import unittest

from microsim import reference
from microsim.reference import GBD, AFibPublished, Burke2024, Kantor2015


def _age_tables(table):
    """The {age group: value} dictionaries inside a GBD table, whether split by sex or not."""
    if all(isinstance(value, dict) for value in table.values()):
        return list(table.values())
    return [table]


class TestReference(unittest.TestCase):
    def test_gbd_tables_are_shares_by_age_group(self):
        for tables in (GBD.prevalence, GBD.incidence):
            for name, table in tables.items():
                for byAge in _age_tables(table):
                    for ageGroup, value in byAge.items():
                        self.assertRegex(ageGroup, r"^\d\d(-\d\d|\+)$", name)
                        self.assertTrue(0 <= value < 1, (name, ageGroup))

    def test_gbd_afib_rises_with_age_to_about_a_fifth(self):
        for sex, at80 in (("male", 0.196), ("female", 0.141)):
            afib = GBD.prevalence["afib"][sex]
            self.assertEqual(0, afib["20-24"])
            self.assertLess(afib["50-54"], afib["70-74"])
            self.assertAlmostEqual(at80, afib["80-84"], delta=0.001)
        # new cases per person per year: under 1% at every age, men above women
        incidence = GBD.incidence["afib"]
        self.assertLess(max(incidence["male"].values()), 0.01)
        self.assertGreater(incidence["male"]["70-74"], incidence["female"]["70-74"])

    def test_every_class_is_exported(self):
        self.assertEqual(
            {"GBD", "AFibPublished", "Burke2024", "Kantor2015"}, set(reference.__all__)
        )
        self.assertEqual(26.0, Kantor2015.baseline2007["anti-hypertensive use (%)"])
        self.assertEqual(45.9, Burke2024.baseline2007["age, years (mean)"])
        self.assertEqual(9.0, AFibPublished.byAgeGroup[(80, 200)])
        self.assertTrue(all(re.match(r"^\d", str(low)) for low, _ in AFibPublished.byAgeGroup))


if __name__ == "__main__":
    unittest.main()
