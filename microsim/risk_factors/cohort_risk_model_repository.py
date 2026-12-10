from microsim.risk_factors.risk_model_repository import RiskModelRepository
from microsim.risk_factors.pvd_model import PVDIncidenceModel
from microsim.risk_factors.age_model import AgeModel
from microsim.risk_factors.risk_factor import StaticRiskFactorsType, DynamicRiskFactorsType
from microsim.risk_factors.cohort_inputs import A1C_LOG_SHIFT, REGULAR_DRINKER


class CohortStaticRiskFactorModelRepository:
    def __init__(self):
        self._repository = {
            StaticRiskFactorsType.RACE_ETHNICITY.value: None,
            StaticRiskFactorsType.EDUCATION.value: None,
            StaticRiskFactorsType.GENDER.value: None,
            StaticRiskFactorsType.SMOKING_STATUS.value: None,
            StaticRiskFactorsType.MODALITY.value: None,
        }


class CohortDynamicRiskFactorModelRepository(RiskModelRepository):
    def __init__(self):
        super().__init__()
        # for a person without AFib the yearly chance of developing it; permanent once on
        self._initialize_probit_risk_model(DynamicRiskFactorsType.AFIB.value, "afibCohortModel")
        self._repository[DynamicRiskFactorsType.PVD.value] = PVDIncidenceModel()
        self._repository[DynamicRiskFactorsType.AGE.value] = AgeModel()
        # a person who is not a regular drinker (under REGULAR_DRINKER a week) is recorded as 0
        self._initialize_two_part_amount_risk_model(
            DynamicRiskFactorsType.ALCOHOL_PER_WEEK.value,
            "anyAlcoholCohortModel",
            "alcoholAmountCohortModel",
            minimum=REGULAR_DRINKER,
        )

        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.HDL.value, "hdlCohortModel", log=True
        )
        self._initialize_linear_risk_model(DynamicRiskFactorsType.BMI.value, "bmiCohortModel")
        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.TOT_CHOL.value, "totCholCohortModel"
        )
        # triglycerides fell in the US over time: age-adjusted geometric mean 123 -> 97 mg/dL from
        # 1999-2000 to 2013-2014, also in people not on lipid-lowering drugs (Rosinger et al., JAMA
        # Cardiol 2017, https://stacks.cdc.gov/view/cdc/91322; our NHANES file reproduces it). The
        # cohort model has no calendar time, so NHANES 1999 advanced 18 years ends above NHANES
        # 2017 (mean 139 vs 120)
        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.TRIG.value, "trigCohortModel", log=True
        )
        # the spec predicts log(A1c - shift); the model returns exp(prediction) + shift
        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.A1C.value, "a1cCohortModel", log=True, logShift=A1C_LOG_SHIFT
        )
        self._initialize_linear_risk_model(DynamicRiskFactorsType.LDL.value, "ldlCohortModel")
        self._initialize_linear_risk_model(DynamicRiskFactorsType.WAIST.value, "waistCohortModel")
        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.CREATININE.value, "creatinineCohortModel", log=True
        )
        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.SBP.value, "logSbpCohortModel", log=True
        )
        self._initialize_linear_risk_model(
            DynamicRiskFactorsType.DBP.value, "logDbpCohortModel", log=True
        )

        self._initialize_probit_risk_model(
            DynamicRiskFactorsType.ANY_PHYSICAL_ACTIVITY.value, "anyPhysicalActivityCohortModel"
        )
