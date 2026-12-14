"""Figures published in papers that simulation results are compared with."""

from microsim.risk_factors.risk_factor import DynamicRiskFactorsType


class Burke2024:
    """The published values that Burke et al., "Development and validation of the Michigan Chronic
    Disease Simulation Model (MICROSIM)", PLOS ONE 19(5):e0300005 (2024), validated MICROSIM
    against, so that a run of the NHANES validation can be printed next to them.
    Every value here comes from outside MICROSIM: survey-weighted NHANES estimates (Table 2 and
    the text describing Fig 2), population-based incidence studies and US population mortality
    (Table 3), and a meta-analysis of BP-lowering trials."""

    citation = (
        "Burke et al., Development and validation of the Michigan Chronic Disease Simulation "
        "Model (MICROSIM), PLOS ONE 19(5):e0300005, 2024"
    )

    # Table 2, the survey-weighted NHANES 2007-2010 cohort.
    baseline2007 = {
        "age, years (mean)": 45.9,
        "female (%)": 51.7,
        "white (%)": 68.4,
        "black (%)": 11.5,
        "hispanic (%)": 13.6,
        "BMI, kg/m2 (mean)": 28.5,
    }

    # Table 2, the survey-weighted NHANES 2013 cohort with hypertension, defined there as
    # SBP > 140/90 mm Hg or taking any anti-hypertensive medication.
    baseline2013Hypertension = {
        "age, years (mean)": 60.0,
        "female (%)": 50.0,
        "white (%)": 71.0,
        "black (%)": 14.0,
        "hispanic (%)": 10.0,
        "BMI, kg/m2 (mean)": 31.0,
        "SBP, mm Hg (mean)": 133.4,
        "DBP, mm Hg (mean)": 71.6,
        "anti-hypertensive use (%)": None,  # value not yet taken from the paper
        "statin use (%)": 41.0,
    }

    # Fig 2 carries no numbers, but the text describing it quotes the DBP and total cholesterol
    # levels of the NHANES 2017 pseudo-cohort
    # that the 18-year simulation was compared against.
    nhanes2017 = {
        (DynamicRiskFactorsType.DBP.value, "mean"): 71.6,
        (DynamicRiskFactorsType.DBP.value, "sd"): 10.9,
        (DynamicRiskFactorsType.TOT_CHOL.value, "mean"): 196.8,
        (DynamicRiskFactorsType.TOT_CHOL.value, "sd"): 41.3,
    }

    # Table 3 and the mortality sentence that follows it. Events per 100,000 population per year
    # age-sex standardized. The two all-race estimates are published as ranges.
    cvIncidence = {
        "MI incidence, all (per 100,000)": (208.0, 284.0),
        "MI incidence, white (per 100,000)": 199.0,
        "MI incidence, black (per 100,000)": 189.0,
        "stroke incidence, all (per 100,000)": (130.0, 400.0),
        "stroke incidence, white (per 100,000)": 208.0,
        "stroke incidence, black (per 100,000)": 331.0,
        "mortality, all (per 100,000)": 729.0,
    }

    # Relative risks per added BP medication,
    treatmentEffects = {
        "stroke RR, 1 BP medication added": 0.79,
        "MI RR, 1 BP medication added": 0.87,
    }


class Kantor2015:
    """Kantor et al., "Trends in Prescription Drug Use Among Adults in the United States From
    1999-2012", JAMA 314(17) (2015), Table 2: survey-weighted NHANES 2007-2008, drugs
    taken in the prior 30 days, adults 20 and over."""

    citation = (
        "Kantor et al., Trends in Prescription Drug Use Among Adults in the United States From "
        "1999-2012, JAMA 314(17), 2015, "
        "https://jamanetwork.com/journals/jama/fullarticle/2467552"
    )

    baseline2007 = {
        "anti-hypertensive use (%)": 26.0,
        "statin use (%)": 15.0,
    }


class Rosinger2017:
    """Rosinger et al., "Trends in Total Cholesterol, Triglycerides, and Low-Density Lipoprotein
    in US Adults, 1999-2014", JAMA Cardiology 2(3):339-341 (2017), Table 1: NHANES adults 20 and
    over, age-adjusted, mg/dL. The declines were similar in people not on lipid-lowering drugs
    (total cholesterol 205 to 193, LDL 127 to 115, triglycerides 121 to 94)."""

    citation = (
        "Rosinger et al., Trends in Total Cholesterol, Triglycerides, and Low-Density Lipoprotein "
        "in US Adults, 1999-2014, JAMA Cardiology 2(3):339-341, 2017, "
        "https://stacks.cdc.gov/view/cdc/91322"
    )

    # quantity: (1999-2000, 2013-2014)
    lipidTrends = {
        "total cholesterol (mean)": (204, 189),
        "LDL (mean)": (126, 111),
        "triglycerides (geometric mean)": (123, 97),
    }


class AFibPublished:
    """Share of people with diagnosed atrial fibrillation in US populations of the 1990s, in
    percent, for the age groups the sources report: 0.5% at 50-59 and "almost 9%" at 80-89,
    doubling with each decade (Kannel et al., Am J Cardiol 82(8A):2N-9N, 1998); 9.0% at 80 and
    over, 0.1% under 55 (Go et al., JAMA 285(18):2370-2375, 2001)."""

    byAgeGroup = {(50, 60): 0.5, (80, 200): 9.0}
