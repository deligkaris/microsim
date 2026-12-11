"""Regression model containers and the bridge classes that evaluate them against a Person.

This package groups two layers of the "coefficients -> person -> risk" machinery:

- Data container (``RegressionModel``): passive holder of
  regression coefficients, standard errors, and residual parameters loaded
  from the ``data/*ModelSpec.json`` files.
- Bridge classes (``LinearRiskFactorModel`` and its subclasses): wrap a container, read
  a Person's attributes, and compute the next risk-factor value or outcome risk (linear,
  logistic, relative risk, probit, rounded-linear and two-part variants).

    from microsim.regression_models import LinearRiskFactorModel, RegressionModel
"""

from microsim.regression_models.regression_model import RegressionModel
from microsim.regression_models.linear_risk_factor_model import LinearRiskFactorModel
from microsim.regression_models.logistic_risk_factor_model import LogisticRiskFactorModel
from microsim.regression_models.rand_intercept_logistic_risk_factor_model import (
    RandInterceptLogisticRiskFactorModel,
)
from microsim.regression_models.relative_risk_factor_model import RelativeRiskFactorModel
from microsim.regression_models.probit_risk_factor_model import (
    ProbitRiskFactorModel,
)
from microsim.regression_models.rounded_linear_risk_factor_model import (
    RoundedLinearRiskFactorModel,
)
from microsim.regression_models.two_part_count_risk_factor_model import (
    TwoPartCountRiskFactorModel,
)
from microsim.regression_models.two_part_amount_risk_factor_model import (
    TwoPartAmountRiskFactorModel,
)

__all__ = [
    "RegressionModel",
    "LinearRiskFactorModel",
    "LogisticRiskFactorModel",
    "RandInterceptLogisticRiskFactorModel",
    "RelativeRiskFactorModel",
    "ProbitRiskFactorModel",
    "RoundedLinearRiskFactorModel",
    "TwoPartCountRiskFactorModel",
    "TwoPartAmountRiskFactorModel",
]
