import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from microsim_inputs.nhanes import derive, download, load
from microsim_inputs.nhanes.impute import impute
from microsim.risk_factors.education import Education


def _drinkers(rows):
    columns = ["year", "alcoholDrinksPerDay", "alcoholFreqQ", "alcoholFreqU", "alcoholFreqCat"]
    frame = pd.DataFrame(rows, columns=columns + ["alcoholLifetime", "alcoholEver"])
    frame["age"] = 40.0
    return frame


class TestAlcoholPerWeek(unittest.TestCase):
    def test_drinks_per_week(self):
        nan = np.nan
        frame = _drinkers(
            [
                ["2005", 2, 3, 1, nan, 1, nan],  # 3 days a week
                ["2005", 2, 4, 2, nan, 1, nan],  # 4 days a month
                ["2005", 1, 52, 3, nan, 1, nan],  # 52 days a year
                ["2005", nan, 0, nan, nan, 1, nan],  # never in the past 12 months
                ["2005", 2, 777, 1, nan, 1, nan],  # how often: refused
                ["2017", 3, nan, nan, 5, nan, 1],  # 2017 category: once a week
                ["2005", nan, nan, nan, nan, 2, nan],  # fewer than 12 drinks in their lifetime
                ["2017", nan, nan, nan, nan, nan, 2],  # never had a drink
                ["2003", 99, 3, 1, nan, 1, nan],  # how much: don't know, up to 2003
                ["2007", 999, 3, 1, nan, 1, nan],  # how much: don't know, from 2005
                ["2007", 50, 1, 1, nan, 1, nan],  # a real value above 40 is kept
            ]
        )
        with mock.patch("builtins.print"):
            result = derive.add_alcohol_per_week(frame).alcoholPerWeek.to_numpy()
        expected = [6, 2 * 4 / 4.345, 52 / 52.14, 0, nan, 3, 0, 0, nan, nan, 50]
        np.testing.assert_allclose(result, expected, equal_nan=True)


class TestDerivedVariables(unittest.TestCase):
    def test_creatinine_is_corrected_in_1999_only(self):
        frame = pd.DataFrame({"year": ["1999", "2001"], "serumCreatinine": [1.0, 1.0]})
        with mock.patch("builtins.print"):
            result = derive.correct_creatinine_1999(frame)
        np.testing.assert_allclose(result.serumCreatinine, [1.013 + 0.147, 1.0])

    def test_smoking_status(self):
        def status(currentSmoker, quantitySmoked):
            row = SimpleNamespace(currentSmoker=currentSmoker, quantitySmoked=quantitySmoked)
            return derive.generateSmokingStatus(row)

        self.assertEqual("2", status(1, 1))  # smokes every day
        self.assertEqual("2", status(2, 1))  # smokes some days
        self.assertEqual("1", status(3, 1))  # not now, 100+ cigarettes in life
        self.assertEqual("0", status(np.nan, 2))

    def test_physical_activity(self):
        names = ["vigorousWork", "moderateWork", "walkBicyle", "vigorousRecreation"]
        names += ["moderateRecreation", "walkBikeOld", "vigorousOld", "moderateOld"]
        frame = pd.DataFrame(2.0, index=range(3), columns=names)
        frame.loc[0, "moderateWork"] = 1
        frame.loc[1, "walkBikeOld"] = 1
        result = derive.add_physical_activity(frame)
        self.assertEqual([1, 1, 0], result.anyPhysicalActivity.tolist())
        self.assertEqual(["anyPhysicalActivity"], list(result.columns))

    def test_people_under_20_get_fixed_values(self):
        frame = pd.DataFrame(
            {
                "age": [15, 30],
                "education": [4, 4],
                "smokingStatus": ["2", "2"],
                "alcoholPerWeek": [5.0, 5.0],
                "anyPhysicalActivity": [0, 0],
            }
        )
        result = derive.assign_kids_values(frame)
        child, adult = result.iloc[0], result.iloc[1]
        self.assertEqual(Education.LESSTHANHIGHSCHOOL.value, child.education)
        self.assertEqual(("0", 0), (child.smokingStatus, child.alcoholPerWeek))
        self.assertEqual(1, child.anyPhysicalActivity)
        self.assertEqual((4, "2", 5.0, 0), tuple(adult[list(frame.columns[1:])]))

    def test_very_low_dbp_becomes_missing(self):
        frame = pd.DataFrame(
            {
                "interviewStatus": [2, 1],
                "meanSBP": [120.0, np.nan],
                "meanDBP": [30.0, 70.0],
                "year": ["2005", "2005"],
                "selfReportHtn": [1, 2],
                "selfReportCurrentHtnMed": [np.nan, 1],
            }
        )
        result = derive.add_interview_and_bp_flags(frame)
        self.assertTrue(np.isnan(result.meanDBP[0]) and result.meanDBP[1] == 70)
        self.assertEqual([1, 0], result.selfReportHtn.tolist())
        self.assertEqual([0, 1], result.selfReportCurrentHtnMed.tolist())


class TestFiles(unittest.TestCase):
    def test_medication_rows_become_one_row_per_person(self):
        drugs = pd.DataFrame(
            {
                "RXDDRGID": ["a", "b", "c"],
                "antiHypertensive": [1, 1, 0],
                "statin": [0, 0, 1],
                "otherLipidLowering": [0, 0, 0],
            }
        )
        # person 3 said no drugs, 4 said yes with an unknown drug, 5 refused
        for useColumn in ["RXDUSE", "RXD030"]:
            meds = pd.DataFrame(
                {
                    "SEQN": [1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    "RXDDRGID": ["a", "b", "c", "c", "", "", ""],
                    useColumn: [1, 1, 1, 1, 2, 1, 7],
                }
            )
            with tempfile.TemporaryDirectory() as folder:
                open(os.path.join(folder, "RXQ_RX_D.XPT"), "w").close()
                with mock.patch.object(load.pd, "read_sas", return_value=meds):
                    load.convertMedsToMedSummaryFiles(folder, drugs)
                summary = pd.read_csv(os.path.join(folder, "medSummary.csv")).set_index("SEQN")
            self.assertEqual([2, 1], summary.loc[1.0, ["antiHypertensive", "statin"]].tolist())
            self.assertEqual([0, 1], summary.loc[2.0, ["antiHypertensive", "statin"]].tolist())
            self.assertEqual([0, 0], summary.loc[3.0, ["antiHypertensive", "statin"]].tolist())
            self.assertEqual([1.0, 2.0, 3.0], summary.index.tolist())

    def test_download_creates_the_folder_and_skips_existing_files(self):
        def fakeDownload(url, path):
            open(path, "w").close()

        with tempfile.TemporaryDirectory() as folder:
            with (
                mock.patch.object(download, "RAW_DIR", folder),
                mock.patch.object(download.urllib.request, "urlretrieve", fakeDownload),
                mock.patch.object(download.pd, "read_sas", return_value=pd.DataFrame()),
            ):
                download.downloadYear(2005, "DEMO_D")
                self.assertTrue(os.path.exists(os.path.join(folder, "2005-2006", "DEMO_D.XPT")))
                with mock.patch.object(download.urllib.request, "urlretrieve") as second:
                    download.downloadYear(2005, "DEMO_D")
                second.assert_not_called()


class TestImputation(unittest.TestCase):
    def _table(self):
        rng = np.random.default_rng(1)
        n = 300
        frame = pd.DataFrame(
            {
                name: rng.normal(100, 10, n)
                for name in ["a1c", "bmi", "hdl", "ldl", "tot_chol", "trig", "waist", "weight"]
                + ["meanSBP", "meanDBP", "alcoholPerWeek", "serumCreatinine", "urineAlbumin"]
            }
        )
        for name in ["antiHypertensive", "statin", "otherLipidLowering", "anyPhysicalActivity"]:
            frame[name] = rng.integers(0, 2, n).astype(float)
        frame.loc[rng.random(n) < 0.2, "ldl"] = np.nan
        frame.loc[rng.random(n) < 0.2, "antiHypertensive"] = np.nan
        frame["age"] = rng.integers(20, 80, n).astype(float)
        frame["gender"] = rng.integers(1, 3, n).astype(float)
        frame["year"] = 2005.0
        frame["timeInUS"] = 1.0
        frame["WTINT2YR"] = 1.0
        for name in ["selfReportMI", "selfReportStroke", "jnc8", "selfReportHtn"]:
            frame[name] = rng.integers(0, 2, n).astype(float)
        frame["selfReportCurrentHtnMed"] = rng.integers(0, 2, n).astype(float)
        for prefix, levels in [("raceEthnicity", 5), ("smokingStatus", 3), ("education", 5)]:
            first = 0 if prefix == "smokingStatus" else 1
            level = rng.integers(first, first + levels, n)
            for value in range(first, first + levels):
                frame[f"{prefix}_{value}"] = (level == value).astype(float)
        return frame

    def test_same_seed_gives_the_same_values(self):
        first = impute(self._table())[0].data
        second = impute(self._table())[0].data
        self.assertFalse(first.isna().any().any())
        pd.testing.assert_frame_equal(first, second)
        other = impute(self._table(), seed=2)[0].data
        self.assertFalse(first.ldl.equals(other.ldl))


if __name__ == "__main__":
    unittest.main()
