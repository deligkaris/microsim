"""Figures from the Global Burden of Disease study (IHME), by age group. Each entry notes the
query that produced it. Shares are fractions of the people in the age group."""

from microsim.outcomes.outcome import OutcomeType
from microsim.risk_factors.risk_factor import DynamicRiskFactorsType


class GBD:
    incidence = {
        # https://vizhub.healthdata.org/gbd-compare/
        # advanced settings, choose idiopathic epilepsy as the cause and measure the incidence (new
        # cases), choose USA as location, 2023
        OutcomeType.EPILEPSY.value: {
            "15-19": 36.47 / 100000,  # new cases per 100,000
            "20-24": 32.39 / 100000,
            "25-29": 28.9 / 100000,
            "30-34": 25.86 / 100000,
            "35-39": 23.27 / 100000,
            "40-44": 22 / 100000,
            "45-49": 22.03 / 100000,
            "50-54": 24.2 / 100000,
            "55-59": 28.45 / 100000,
            "60-64": 30.6 / 100000,
            "65-69": 28.99 / 100000,
            "70-74": 30.53 / 100000,
            "75-79": 35.27 / 100000,
            "80-84": 38.16 / 100000,
            "85-89": 39.19 / 100000,
            "90-94": 43.53 / 100000,
            "95-99": 51.47 / 100000,
        },
        # https://vizhub.healthdata.org/gbd-compare/sex-differences (GBD 2023 study)
        # atrial fibrillation and flutter as the cause, new cases per 100,000 a year, USA, 2019,
        # by sex. The export lists the 25 GBD age groups in order without naming them; the
        # groups below were matched by position and agree with the both-sexes export of the GBD
        # results tool
        DynamicRiskFactorsType.AFIB.value: {
            "male": {
                "20-24": 0.00 / 100000,
                "25-29": 0.00 / 100000,
                "30-34": 12.31 / 100000,
                "35-39": 36.83 / 100000,
                "40-44": 61.22 / 100000,
                "45-49": 85.51 / 100000,
                "50-54": 140.43 / 100000,
                "55-59": 224.84 / 100000,
                "60-64": 421.69 / 100000,
                "65-69": 715.67 / 100000,
                "70-74": 896.45 / 100000,
                "75-79": 976.55 / 100000,
                "80-84": 855.25 / 100000,
                "85-89": 577.11 / 100000,
                "90-94": 417.80 / 100000,
                "95+": 363.25 / 100000,
            },
            "female": {
                "20-24": 0.00 / 100000,
                "25-29": 0.00 / 100000,
                "30-34": 4.19 / 100000,
                "35-39": 12.57 / 100000,
                "40-44": 22.39 / 100000,
                "45-49": 33.67 / 100000,
                "50-54": 58.74 / 100000,
                "55-59": 97.40 / 100000,
                "60-64": 236.95 / 100000,
                "65-69": 469.34 / 100000,
                "70-74": 680.57 / 100000,
                "75-79": 864.56 / 100000,
                "80-84": 790.59 / 100000,
                "85-89": 505.38 / 100000,
                "90-94": 339.51 / 100000,
                "95+": 279.29 / 100000,
            },
        },
    }

    prevalence = {
        # https://vizhub.healthdata.org/gbd-compare/
        # cardiovascular diseases as the cause, prevalence as the measure, USA, 1999
        OutcomeType.CARDIOVASCULAR.value: {
            "male": {
                "50-54": 0.173,
                "55-59": 0.262,
                "60-64": 0.372,
                "65-69": 0.495,
                "70-74": 0.604,
            },
            "female": {
                "50-54": 0.121,
                "55-59": 0.176,
                "60-64": 0.253,
                "65-69": 0.356,
                "70-74": 0.459,
            },
        },
        # https://vizhub.healthdata.org/gbd-compare/
        # stroke as the cause, prevalence as the measure, USA, 1999
        OutcomeType.STROKE.value: {
            "male": {
                "50-54": 0.0217,
                "55-59": 0.0315,
                "60-64": 0.0448,
                "65-69": 0.0608,
                "70-74": 0.0793,
            },
            "female": {
                "50-54": 0.0208,
                "55-59": 0.0289,
                "60-64": 0.0397,
                "65-69": 0.0529,
                "70-74": 0.0681,
            },
        },
        # https://vizhub.healthdata.org/gbd-compare/
        # myocardial infarction as the cause, prevalence as the measure, USA, 1999
        # reference only: the MI prevalence partition model is deliberately not fit to these
        OutcomeType.MI.value: {
            "male": {
                "50-54": 0.0678,
                "55-59": 0.106,
                "60-64": 0.151,
                "65-69": 0.203,
                "70-74": 0.255,
            },
            "female": {
                "50-54": 0.0302,
                "55-59": 0.0460,
                "60-64": 0.0662,
                "65-69": 0.0928,
                "70-74": 0.124,
            },
        },
        # same source as the incidence for epilepsy
        OutcomeType.EPILEPSY.value: {
            "15-19": 357.92 / 100000,
            "20-24": 389.97 / 100000,
            "25-29": 410.65 / 100000,
            "30-34": 421.19 / 100000,
            "35-39": 420.72 / 100000,
            "40-44": 414.28 / 100000,
            "45-49": 406.95 / 100000,
            "50-54": 405.5 / 100000,
            "55-59": 426.42 / 100000,
            "60-64": 471.44 / 100000,
            "65-69": 518.82 / 100000,
            "70-74": 558.18 / 100000,
            "75-79": 606.17 / 100000,
            "80-84": 661.24 / 100000,
            "85-89": 713.16 / 100000,
            "90-94": 764.64 / 100000,
            "95-99": 834.57 / 100000,
        },
        # https://vizhub.healthdata.org/gbd-compare/sex-differences (GBD 2023 study)
        # atrial fibrillation and flutter as the cause, prevalent cases per 100,000, USA, 2019,
        # by sex. The export lists the 25 GBD age groups in order without naming them; the
        # groups below were matched by position and agree with the both-sexes export of the GBD
        # results tool
        DynamicRiskFactorsType.AFIB.value: {
            "male": {
                "20-24": 0.00 / 100000,
                "25-29": 0.00 / 100000,
                "30-34": 20.90 / 100000,
                "35-39": 143.62 / 100000,
                "40-44": 388.73 / 100000,
                "45-49": 756.84 / 100000,
                "50-54": 1298.49 / 100000,
                "55-59": 2206.33 / 100000,
                "60-64": 3717.57 / 100000,
                "65-69": 6534.16 / 100000,
                "70-74": 10575.79 / 100000,
                "75-79": 15133.09 / 100000,
                "80-84": 19591.30 / 100000,
                "85-89": 22620.37 / 100000,
                "90-94": 23884.62 / 100000,
                "95+": 23235.55 / 100000,
            },
            "female": {
                "20-24": 0.00 / 100000,
                "25-29": 0.00 / 100000,
                "30-34": 7.12 / 100000,
                "35-39": 49.02 / 100000,
                "40-44": 135.32 / 100000,
                "45-49": 275.73 / 100000,
                "50-54": 495.69 / 100000,
                "55-59": 884.05 / 100000,
                "60-64": 1633.15 / 100000,
                "65-69": 3387.26 / 100000,
                "70-74": 6235.37 / 100000,
                "75-79": 10016.54 / 100000,
                "80-84": 14129.97 / 100000,
                "85-89": 16883.46 / 100000,
                "90-94": 17938.22 / 100000,
                "95+": 17315.90 / 100000,
            },
        },
    }
