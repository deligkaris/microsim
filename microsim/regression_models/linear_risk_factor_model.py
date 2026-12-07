import numpy as np

# conceptually, what this class does is bridge the regression model and the person


class LinearRiskFactorModel:
    """Linear predictor = intercept + sum of coefficient x input.

    inputs maps every non-intercept coefficient name to a function computing that input from a
    Person (see model_inputs.py); a coefficient without an input fails at construction."""

    def __init__(
        self, regression_model, inputs, log_transform=False, draw_residual=False, log_shift=0.0
    ):
        self.standard_errors = regression_model._coefficient_standard_errors
        self.log_transform = log_transform
        # a log model of (value - log_shift) returns exp(...) + log_shift
        self.log_shift = log_shift
        self.draw_residual = draw_residual  # add a residual draw (person's rng) to every estimate
        if hasattr(regression_model, "_residual_mean") and hasattr(
            regression_model, "_residual_standard_deviation"
        ):
            self.residual_mean = regression_model._residual_mean
            self.residual_standard_deviation = regression_model._residual_standard_deviation

        self.parameters = {**(regression_model._coefficients)}
        self.non_intercept_params = {k: v for k, v in self.parameters.items() if k != "Intercept"}
        missing = [k for k in self.non_intercept_params if k not in inputs]
        if missing:
            raise ValueError(f"{type(self).__name__}: no input defined for {missing}")
        self.inputs = inputs

    def draw_from_residual_distribution(self, rng=None):
        if not (hasattr(self, "residual_mean") and hasattr(self, "residual_standard_deviation")):
            raise RuntimeError(
                "Cannot draw from residual distribution: model does not have residual information"
            )
        return rng.normal(loc=self.residual_mean, scale=self.residual_standard_deviation, size=1)[
            0
        ]

    def get_intercept(self):
        return self.parameters["Intercept"]

    def get_risk_for_person(self, person, rng, years):
        linear_predictor = self.estimate_next_risk(person)
        return linear_predictor

    # the residual is on the model's scale: log models add it before exponentiating
    def estimate_next_risk(self, person, rng=None, withResidual=False):
        linearPredictor = self.get_intercept()
        for coeff_name, coeff_val in self.non_intercept_params.items():
            linearPredictor += coeff_val * self.inputs[coeff_name](person)

        if withResidual or self.draw_residual:
            linearPredictor += self.draw_from_residual_distribution(
                rng=rng if rng is not None else person._rng
            )

        if self.log_transform:
            return np.exp(linearPredictor) + self.log_shift
        return linearPredictor
