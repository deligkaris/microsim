"""Building blocks for model input tables.

An input table maps each coefficient name of a model to a function that computes that input from a
Person. LinearRiskFactorModel multiplies each input by its coefficient and sums them.

Parallel runs pickle the models, so table entries must be picklable: use these helpers or named
module-level functions, never lambdas.
"""

import numpy as np

from microsim.risk_factors.race_ethnicity import RaceEthnicity


def race(person):
    """Race as the specs see it: they were trained on NHANES, which has no Asian category, so Asian
    maps to white."""
    raceEthnicity = person._raceEthnicity
    if raceEthnicity == RaceEthnicity.ASIAN:
        return RaceEthnicity.NON_HISPANIC_WHITE
    return raceEthnicity


class _Attr:
    def __init__(self, name):
        self._attr = "_" + name

    def __call__(self, person):
        return getattr(person, self._attr)


class _Last(_Attr):
    def __call__(self, person):
        return getattr(person, self._attr)[-1]


class _LogLast(_Attr):
    def __call__(self, person):
        return np.log(getattr(person, self._attr)[-1])


class _LogLastAbove(_Attr):
    def __init__(self, name, floor):
        super().__init__(name)
        self._floor = floor

    def __call__(self, person):
        # values under floor + 0.05 are read as floor + 0.05 (as in the notebook fit): log defined
        return np.log(max(getattr(person, self._attr)[-1], self._floor + 0.05) - self._floor)


class _Mean(_Attr):
    def __call__(self, person):
        return np.mean(getattr(person, self._attr))


class _MeanLog(_Attr):
    def __call__(self, person):
        return np.mean(np.log(getattr(person, self._attr)))


class _Indicator(_Attr):
    def __init__(self, name, value):
        super().__init__(name)
        self._value = value

    def __call__(self, person):
        return 1 if getattr(person, self._attr) == self._value else 0


class _AgeBetween:
    def __init__(self, low, high):
        self._low, self._high = low, high

    def __call__(self, person):
        return 1 if self._low <= person._age[-1] < self._high else 0


class _AgeAbove:
    def __init__(self, age):
        self._age = age

    def __call__(self, person):
        return max(person._age[-1] - self._age, 0)


class _RaceIndicator:
    def __init__(self, value):
        self._value = value

    def __call__(self, person):
        return 1 if race(person) == self._value else 0


class _Product:
    def __init__(self, inputs):
        self._inputs = inputs

    def __call__(self, person):
        value = 1
        for f in self._inputs:
            value = value * f(person)
        return value


def attr(name):
    """A scalar attribute or property as is, e.g. attr("gender") is person._gender."""
    return _Attr(name)


def last(name):
    """Latest value of a history attribute, e.g. last("hdl") is person._hdl[-1]."""
    return _Last(name)


def log_last(name):
    """Log of the latest value, e.g. log_last("sbp") is log(person._sbp[-1])."""
    return _LogLast(name)


def log_last_above(name, floor):
    """Log of the latest value's distance above floor, e.g. log(person._a1c[-1] - 4)."""
    return _LogLastAbove(name, floor)


def mean(name):
    """Mean of a history attribute over all waves so far, e.g. mean("hdl")."""
    return _Mean(name)


def mean_log(name):
    """Mean of the logs of a history attribute over all waves so far."""
    return _MeanLog(name)


def indicator(name, value):
    """1 if a static attribute equals value, else 0 (the spec's name[T.value] term)."""
    return _Indicator(name, value)


def age_between(low, high):
    """1 if the current age is in [low, high), else 0 (a spec's age category term)."""
    return _AgeBetween(low, high)


def age_above(age):
    """Years of the current age above the given age, 0 below it (a change of the age slope)."""
    return _AgeAbove(age)


def race_indicator(value):
    """1 if race(person) equals value, else 0 (the spec's raceEthnicity[T.value] term)."""
    return _RaceIndicator(value)


def product(*inputs):
    """Product of other inputs (the spec's a#b interaction term)."""
    return _Product(inputs)
