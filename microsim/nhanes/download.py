"""Downloads the NHANES files from CDC (notebook cells 3, 4 and 5)."""

import os
import urllib.request

import pandas as pd

# the raw CDC files, one folder per cycle (ignored by git)
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")


# https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPX_F.xpt
def downloadYear(year, stem):
    plusOne = year + 1
    dirName = os.path.join(RAW_DIR, str(year) + "-" + str(plusOne))
    os.makedirs(dirName, exist_ok=True)
    fileName = os.path.join(dirName, stem + ".XPT")
    if not os.path.exists(fileName):  # a file already downloaded is not downloaded again
        url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/" + str(year) + "/DataFiles/" + stem
        # a partial download never has the final name
        urllib.request.urlretrieve(url + ".XPT", fileName + ".part")
        os.replace(fileName + ".part", fileName)
    return pd.read_sas(fileName).copy()


# https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/DEMO.xpt
def loadBaseFilesForYear(year, suffix):
    # DIQ (diabetes questionnaire) was in this list, no variable is taken from it
    baseFileStems = ["DEMO", "MCQ", "SMQ", "GHB", "HDL", "TCHOL", "BMX", "BPX", "TRIGLY", "BPQ"]
    baseFileStems.append("BIOPRO")
    for baseStem in baseFileStems:
        if suffix == "":
            stem = baseStem
        else:
            stem = baseStem + "_" + suffix
        # these have other names before 2005, see the lists in download_all
        if not ((baseStem in ["GHB", "HDL", "TCHOL", "TRIGLY", "BIOPRO"]) & (year < 2005)):
            print(year, stem)
            downloadYear(year, stem)


def loadFilesForStems(stems):
    stemIndex = 0
    for year in list(range(1999, 2018, 2)):
        downloadYear(year, stems[stemIndex])
        stemIndex += 1


def download_all():
    """Downloads every file the build needs, for the cycles 1999-2000 to 2017-2018."""
    loadBaseFilesForYear(1999, "")
    loadBaseFilesForYear(2001, "B")
    loadBaseFilesForYear(2003, "C")
    loadBaseFilesForYear(2005, "D")
    loadBaseFilesForYear(2007, "E")
    loadBaseFilesForYear(2009, "F")
    loadBaseFilesForYear(2011, "G")
    loadBaseFilesForYear(2013, "H")
    loadBaseFilesForYear(2015, "I")
    loadBaseFilesForYear(2017, "J")

    # the notebook also downloaded the glucose files (GLU), no variable is taken from them

    paqFileStems = ["PAQ", "PAQ_B", "PAQ_C", "PAQ_D", "PAQ_E", "PAQ_F", "PAQ_G", "PAQ_H"]
    paqFileStems += ["PAQ_I", "PAQ_J"]
    loadFilesForStems(paqFileStems)

    rxFileStems = ["RXQ_RX", "RXQ_RX_B", "RXQ_RX_C", "RXQ_RX_D", "RXQ_RX_E", "RXQ_RX_F"]
    rxFileStems += ["RXQ_RX_G", "RXQ_RX_H", "RXQ_RX_I", "RXQ_RX_J"]
    loadFilesForStems(rxFileStems)

    alcFileStems = ["ALQ", "ALQ_B", "ALQ_C", "ALQ_D", "ALQ_E", "ALQ_F", "ALQ_G", "ALQ_H"]
    alcFileStems += ["ALQ_I", "ALQ_J"]
    loadFilesForStems(alcFileStems)

    bpqFileStems = ["BPQ", "BPQ_B", "BPQ_C", "BPQ_D", "BPQ_E", "BPQ_F", "BPQ_G", "BPQ_H"]
    bpqFileStems += ["BPQ_I", "BPQ_J"]
    loadFilesForStems(bpqFileStems)

    metabolicPanelStems = ["LAB18", "L40_B", "L40_C", "BIOPRO_D", "BIOPRO_E", "BIOPRO_F"]
    metabolicPanelStems += ["BIOPRO_G", "BIOPRO_H", "BIOPRO_I", "BIOPRO_J"]
    loadFilesForStems(metabolicPanelStems)

    albCreatinineStemps = ["LAB16", "L16_B", "L16_C", "ALB_CR_D", "ALB_CR_E", "ALB_CR_F"]
    albCreatinineStemps += ["ALB_CR_G", "ALB_CR_H", "ALB_CR_I", "ALB_CR_J"]
    loadFilesForStems(albCreatinineStemps)

    # 1999-2003 files for total cholesterol + HDL, triglycerides + LDL, A1c (other names
    # before 2005)
    earlyLabStems = {
        1999: ["LAB13", "LAB13AM", "LAB10"],
        2001: ["L13_B", "L13AM_B", "L10_B"],
        2003: ["L13_C", "L13AM_C", "L10_C"],
    }
    for year, stems in earlyLabStems.items():
        for stem in stems:
            downloadYear(year, stem)


def get_drug_datafile():
    """The CDC drug table with a flag for each drug class the build counts."""
    # level one gets us to cardiovascular meds...these are the level 2 value-counts
    # search for rxq_drug here: https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx
    drugDatafile = downloadYear(1988, "RXQ_DRUG")  # there is no other rxq_drug file
    drugDatafile["antiHypertensive"] = 0
    drugDatafile["statin"] = 0
    drugDatafile["otherLipidLowering"] = 0
    drugDatafile.loc[
        (
            (drugDatafile.RXDDCI1A == 40)
            & (drugDatafile.RXDDCI1B.isin([42, 43, 44, 47, 48, 49, 53, 55, 56]))
        ),
        "antiHypertensive",
    ] = 1
    drugDatafile.loc[
        (
            (drugDatafile.RXDDCI1A == 358)
            & (drugDatafile.RXDDCI1B == 19)
            & (drugDatafile.RXDDCI1C == 173)
        ),
        "statin",
    ] = 1
    drugDatafile.loc[
        (
            (drugDatafile.RXDDCI1A == 358)
            & (drugDatafile.RXDDCI1B == 19)
            & (drugDatafile.RXDDCI1C.isin([174, 241, 252, 316, 317]))
        ),
        "otherLipidLowering",
    ] = 1
    return drugDatafile
