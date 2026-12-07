"""Small hand-built populations for the Population tests: every expected number in those tests can
be worked out from the six people described in six_people."""

import pandas as pd

from microsim.outcomes.outcome import OutcomeType
from microsim.population.population import Population
from microsim.population.population_factory import PopulationFactory
from microsim.risk_factors.gender import NHANESGender
from microsim.risk_factors.race_ethnicity import RaceEthnicity
from microsim.test.test_person_functions import (
    _build_person,
    _death,
    _mi,
    _prior_mi,
    _prior_stroke,
    _set_waves,
    _stroke,
)

STROKE, MI, DEATH = OutcomeType.STROKE, OutcomeType.MI, OutcomeType.DEATH
_modelRepository = None


def build_population(people):
    """A Population of the given Person objects with the NHANES model repository."""
    global _modelRepository
    if _modelRepository is None:  # building it loads every spec, so do it once
        _modelRepository = PopulationFactory.get_nhanes_population_model_repo()
    return Population(pd.Series(people), _modelRepository)


def six_people():
    """name  sex     race      ages     sbp  events
    A     male    white     60-63    100  stroke at 61
    B     female  black     70-73    110  stroke before the simulation, stroke at 72
    C     male    white     64-67    120  MI at 66
    D     female  white     50-53    130  none
    E     male    black     80-81    140  fatal stroke and death at 81
    F     female  hispanic  66-69    150  MI before the simulation"""
    male, female = NHANESGender.MALE, NHANESGender.FEMALE
    white, black = RaceEthnicity.NON_HISPANIC_WHITE, RaceEthnicity.NON_HISPANIC_BLACK
    specs = [
        ("A", male, white, 60, 100, 3),
        ("B", female, black, 70, 110, 3),
        ("C", male, white, 64, 120, 3),
        ("D", female, white, 50, 130, 3),
        ("E", male, black, 80, 140, 1),
        ("F", female, RaceEthnicity.MEXICAN_AMERICAN, 66, 150, 3),
    ]
    people = {}
    for name, gender, race, age, sbp, waves in specs:
        person = _build_person(age=age, sbp=sbp, gender=gender, raceEthnicity=race)
        person._name = name
        _set_waves(person, waves)
        people[name] = person
    people["A"]._outcomes[STROKE].append(_stroke(61))
    people["B"]._outcomes[STROKE] += [_prior_stroke(), _stroke(72)]
    people["C"]._outcomes[MI].append(_mi(66))
    people["E"]._outcomes[STROKE].append(_stroke(81, fatal=True))
    people["E"]._outcomes[DEATH].append(_death(81))
    people["F"]._outcomes[MI].append(_prior_mi())
    return list(people.values())


def six_people_population():
    population = build_population(six_people())
    population._waveCompleted = 3
    return population
