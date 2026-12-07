from microsim.risk_factors.risk_model_repository import RiskModelRepository
from microsim.regression_models.rounded_linear_risk_factor_model import (
    RoundedLinearRiskFactorModel,
)
from microsim.common.data_loader import load_regression_model
from microsim.risk_factors.pvd_model import PVDIncidenceModel
from microsim.risk_factors.age_model import AgeModel
from microsim.risk_factors.afib_model import AFibIncidenceModel
from microsim.risk_factors.risk_factor import StaticRiskFactorsType, DynamicRiskFactorsType
from microsim.risk_factors.cohort_inputs import A1C_LOG_SHIFT, COHORT_INPUTS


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
        self._repository[DynamicRiskFactorsType.AFIB.value] = AFibIncidenceModel()
        self._repository[DynamicRiskFactorsType.PVD.value] = PVDIncidenceModel()
        self._repository[DynamicRiskFactorsType.AGE.value] = AgeModel()
        self._repository[DynamicRiskFactorsType.ALCOHOL_PER_WEEK.value] = AlcoholModel(
            load_regression_model("alcoholDrinksPerWeekCohortModel"), COHORT_INPUTS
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

        self._initialize_linear_probability_risk_model(
            DynamicRiskFactorsType.ANY_PHYSICAL_ACTIVITY.value, "anyPhysicalActivityCohortModel"
        )


class AlcoholModel(RoundedLinearRiskFactorModel):
    # returns drinks/week; deterministic: unlike the annual cohort models, no yearly noise is drawn
    def estimate_next_risk(self, person):
        drinks = super(RoundedLinearRiskFactorModel, self).estimate_next_risk(person)
        return round(drinks) if drinks > 0 else 0
