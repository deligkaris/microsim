import os

import numpy as np
import pandas as pd

from microsim.population.population_factory import PopulationFactory
from microsim.person.person_filter_factory import PersonFilterFactory
from microsim.risk_factors.risk_factor import DynamicRiskFactorsType, StaticRiskFactorsType
from microsim.risk_factors.education import Education
from microsim.risk_factors.gender import NHANESGender
from microsim.risk_factors.race_ethnicity import RaceEthnicity
from microsim.risk_factors.smoking_status import SmokingStatus
from microsim.default_treatments.default_treatments import DefaultTreatmentsType
from microsim.risk_factors.cohort_inputs import REGULAR_DRINKER
from microsim.trials.trial_description import NhanesTrialDescription
from microsim.trials.trial import Trial
from microsim.trials.trial_outcome_assessor_factory import TrialOutcomeAssessorFactory
from microsim.trials.trial_outcome_assessor import AnalysisType
from microsim.trials.trial_type import TrialType
from microsim.outcomes.outcome import OutcomeType
from microsim.reference import GBD, Burke2024, Kantor2015, Rosinger2017


class Validation:
    @staticmethod
    def _percent_of(proportions, categoryValues):
        """Returns, as a percentage, the share of a proportions dictionary (see
        Population.get_summary_at_index) held by the given category values. Keys are compared
        as ints, so the enum members the proportions are keyed by and plain ints both match."""
        return 100.0 * sum(
            [prop for key, prop in proportions.items() if int(key) in categoryValues]
        )

    @staticmethod
    def _baseline_metrics(pop):
        """Returns the quantities Burke2024 tabulates in Table 2 for a population at baseline, in
        the units the paper uses: means for the continuous variables, percentages for the
        categorical ones. Keyed by the metric names of the Burke2024 reference dictionaries."""
        summary = pop.get_summary_at_index(0)
        continuous = summary["continuous"]
        proportions = summary["proportions"]
        # anti-hypertensives are a continuous treatment (a count), so the share of people taking
        # any
        # of them is not in the proportions of the summary and is obtained from the counts directly
        antiHypertensiveCounts = pop.get_attr_at_index(
            DefaultTreatmentsType.ANTI_HYPERTENSIVE_COUNT.value, 0
        )
        return {
            "age, years (mean)": continuous[DynamicRiskFactorsType.AGE.value]["mean"],
            "BMI, kg/m2 (mean)": continuous[DynamicRiskFactorsType.BMI.value]["mean"],
            "SBP, mm Hg (mean)": continuous[DynamicRiskFactorsType.SBP.value]["mean"],
            "DBP, mm Hg (mean)": continuous[DynamicRiskFactorsType.DBP.value]["mean"],
            "female (%)": Validation._percent_of(
                proportions[StaticRiskFactorsType.GENDER.value], [NHANESGender.FEMALE]
            ),
            "white (%)": Validation._percent_of(
                proportions[StaticRiskFactorsType.RACE_ETHNICITY.value],
                [RaceEthnicity.NON_HISPANIC_WHITE],
            ),
            "black (%)": Validation._percent_of(
                proportions[StaticRiskFactorsType.RACE_ETHNICITY.value],
                [RaceEthnicity.NON_HISPANIC_BLACK],
            ),
            "hispanic (%)": Validation._percent_of(
                proportions[StaticRiskFactorsType.RACE_ETHNICITY.value],
                [RaceEthnicity.MEXICAN_AMERICAN, RaceEthnicity.OTHER_HISPANIC],
            ),
            "anti-hypertensive use (%)": float(
                100.0 * np.mean([count > 0 for count in antiHypertensiveCounts])
            ),
            "statin use (%)": Validation._percent_of(
                proportions[DefaultTreatmentsType.STATIN.value], [1]
            ),
        }

    @staticmethod
    def nhanes_baseline_pop():
        """This function performs the simulation for the validation of the creation of the
        population (baseline models only). Each population is printed next to its published
        values: Burke2024 Table 2, and Kantor2015 for the 2007 statin and BP drug shares.
        Returns {"2007": metrics, "2013Hypertension": metrics, "afib2017": table}: the Table 2
        quantities of each of the two populations (see _baseline_metrics), and AFib by age and
        gender in NHANES 2017 as created against GBD (afib_prevalence_at_baseline)."""
        print("\nVALIDATION OF BASELINE SIMULATED POPULATION")
        Validation._print_section("2007 Nhanes")
        popSize = 100000
        pop = PopulationFactory.get_nhanes_population(
            n=popSize, year=2007, personFilters=None, nhanesWeights=True, distributions=False
        )
        pop.print_baseline_summary()
        metrics2007 = Validation._baseline_metrics(pop)
        Validation._print_baseline_vs_published("2007", metrics2007)
        Validation._print_section("2013 Hypertension")
        # hypertension as Burke2024 defines it in Table 2: SBP > 140/90 mm Hg or on any
        # anti-hypertensive medication. Selecting only those on medication would make a population
        # that is 100% medicated, which is not the population the published estimates describe.
        pf = PersonFilterFactory.get_person_filter(["adult"])
        pf.add_filter(
            filterType="df",
            filterName="hypertension",
            filterFunction=lambda x: (
                (x[DynamicRiskFactorsType.SBP.value] > 140)
                | (x[DynamicRiskFactorsType.DBP.value] > 90)
                | (x[DefaultTreatmentsType.ANTI_HYPERTENSIVE_COUNT.value] > 0)
            ),
        )
        pop = PopulationFactory.get_nhanes_population(
            n=popSize, year=2013, personFilters=pf, nhanesWeights=True, distributions=False
        )
        pop.print_baseline_summary()
        metrics2013 = Validation._baseline_metrics(pop)
        Validation._print_baseline_vs_published("2013Hypertension", metrics2013)
        # AFib is not in NHANES: the baseline AFib model against GBD 2019, on the survey year
        # closest to it
        Validation._print_section("2017 Nhanes, AFib")
        pop = PopulationFactory.get_nhanes_population(
            n=popSize, year=2017, personFilters=None, nhanesWeights=True, distributions=False
        )
        afib = Validation.afib_prevalence_at_baseline(pop)
        Validation._print_sources(Burke_2024=Burke2024, Kantor_2015=Kantor2015, GBD_2019=GBD)
        return {"2007": metrics2007, "2013Hypertension": metrics2013, "afib2017": afib}

    # --- over time validation by group (nhanes_over_time_by_group) ---
    overTimePopSize = 100000
    # a cell is off when the simulated mean is further than this from the NHANES one ...
    overTimeMeanTolerance = 0.3  # ... in NHANES standard deviations (continuous variables)
    overTimeShareTolerance = 0.1  # ... as a share (yes/no variables)
    # ... or when simulated SD / NHANES SD is outside this range (continuous variables)
    overTimeSpreadRange = (0.7, 1.3)
    _ANY_BP_MEDICATION = "anyAntiHypertensive"
    # 1+ drinks a week: the cohorts the alcohol model is fit on record few amounts under 1, NHANES
    # many, so this share is the comparable quantity
    _REGULAR_DRINKER = "regularDrinker"
    # variable: (label, decimals)
    _OVER_TIME_CONTINUOUS = {
        DynamicRiskFactorsType.SBP.value: ("SBP", 1),
        DynamicRiskFactorsType.DBP.value: ("DBP", 1),
        DynamicRiskFactorsType.A1C.value: ("A1c", 2),
        DynamicRiskFactorsType.HDL.value: ("HDL", 1),
        DynamicRiskFactorsType.LDL.value: ("LDL", 1),
        DynamicRiskFactorsType.TRIG.value: ("triglycerides", 1),
        DynamicRiskFactorsType.TOT_CHOL.value: ("total cholesterol", 1),
        DynamicRiskFactorsType.BMI.value: ("BMI", 1),
        DynamicRiskFactorsType.WAIST.value: ("waist", 1),
        DynamicRiskFactorsType.CREATININE.value: ("creatinine", 2),
        DefaultTreatmentsType.ANTI_HYPERTENSIVE_COUNT.value: ("BP medications (number)", 2),
        DynamicRiskFactorsType.ALCOHOL_PER_WEEK.value: ("alcohol (drinks/week)", 1),
    }
    _OVER_TIME_SHARES = {
        DynamicRiskFactorsType.ANY_PHYSICAL_ACTIVITY.value: "physical activity (%)",
        DefaultTreatmentsType.STATIN.value: "statin (%)",
        _ANY_BP_MEDICATION: "on BP medication (%)",
        _REGULAR_DRINKER: "1+ drinks a week (%)",
    }
    _OVER_TIME_AGE_GROUPS = [(36, 46), (46, 56), (56, 66), (66, 76), (76, 200)]
    _OVER_TIME_SEXES = {"men": [NHANESGender.MALE], "women": [NHANESGender.FEMALE]}
    _OVER_TIME_RACES = {
        "white": [RaceEthnicity.NON_HISPANIC_WHITE],
        "black": [RaceEthnicity.NON_HISPANIC_BLACK],
        "hispanic": [RaceEthnicity.MEXICAN_AMERICAN, RaceEthnicity.OTHER_HISPANIC],
    }

    @staticmethod
    def _age_group_label(low, high):
        return f"{low}+" if high >= 120 else f"{low}-{high - 1}"

    @staticmethod
    def _over_time_frame(people, index):
        """One row per person alive at index: the compared variables at that index, plus age,
        gender and race."""
        people = [person for person in people if person.is_alive_at_index(index)]
        variables = list(Validation._OVER_TIME_CONTINUOUS) + list(Validation._OVER_TIME_SHARES)
        variables.remove(Validation._ANY_BP_MEDICATION)
        variables.remove(Validation._REGULAR_DRINKER)
        variables.append(DynamicRiskFactorsType.AGE.value)
        frame = pd.DataFrame(
            {v: [float(getattr(person, "_" + v)[index]) for person in people] for v in variables}
        )
        count = frame[DefaultTreatmentsType.ANTI_HYPERTENSIVE_COUNT.value]
        frame[Validation._ANY_BP_MEDICATION] = (count > 0).astype(float)
        drinks = frame[DynamicRiskFactorsType.ALCOHOL_PER_WEEK.value]
        frame[Validation._REGULAR_DRINKER] = (drinks >= REGULAR_DRINKER).astype(float)
        frame["gender"] = [int(person._gender) for person in people]
        frame["race"] = [int(person._raceEthnicity) for person in people]
        return frame

    @staticmethod
    def _over_time_groups(lowAge=36):
        """Returns {table title: [(group label, selector)]}; a selector picks a frame's rows.
        lowAge: the youngest age compared; below 36 it adds one younger age group."""

        def ages(low, high):
            return lambda d: (d["age"] >= low) & (d["age"] < high)

        def among(column, values):
            return lambda d: d[column].isin([int(value) for value in values])

        def both(first, second):
            return lambda d: first(d) & second(d)

        ageGroups = [
            (Validation._age_group_label(low, high), ages(low, high))
            for low, high in [(lowAge, 36)] * (lowAge < 36) + Validation._OVER_TIME_AGE_GROUPS
        ]
        sexes = [(sex, among("gender", v)) for sex, v in Validation._OVER_TIME_SEXES.items()]
        races = [(race, among("race", v)) for race, v in Validation._OVER_TIME_RACES.items()]
        tables = {
            "by age group": [("all", ages(0, 200))] + ageGroups,
            "by sex": sexes,
            "by race": races,
        }
        for sex, isSex in sexes:
            tables[f"{sex} by age group"] = [
                (f"{sex} {label}", both(isSex, inAges)) for label, inAges in ageGroups
            ]
        return tables

    @staticmethod
    def _group_table(sim, nhanes, tables):
        """Compares the two frames of _over_time_frame in every group of tables (see
        _over_time_groups). One row per variable and group: the two means, their gap (in standard
        deviations of the whole NHANES frame, or as a share for yes/no variables), the ratio of
        the two SDs, and whether the cell is off, and off on the mean (see the tolerances)."""
        low, high = Validation.overTimeSpreadRange
        rows = []
        with np.errstate(invalid="ignore"):  # an empty group gives nan, handled below
            for title, groups in tables.items():
                for label, selector in groups:
                    s, n = sim[selector(sim)], nhanes[selector(nhanes)]
                    for variable in Validation._OVER_TIME_CONTINUOUS:
                        gap = (s[variable].mean() - n[variable].mean()) / nhanes[variable].std()
                        ratio = s[variable].std() / n[variable].std()
                        offOnMean = not abs(gap) <= Validation.overTimeMeanTolerance
                        off = offOnMean or not low <= ratio <= high
                        rows.append(
                            (title, label, variable, s[variable].mean(), n[variable].mean())
                        )
                        rows[-1] += (gap, ratio, off, offOnMean, len(s), len(n))
                    for variable in Validation._OVER_TIME_SHARES:
                        gap = s[variable].mean() - n[variable].mean()
                        off = not abs(gap) <= Validation.overTimeShareTolerance
                        rows.append(
                            (title, label, variable, s[variable].mean(), n[variable].mean())
                        )
                        rows[-1] += (gap, np.nan, off, off, len(s), len(n))
        columns = ["table", "group", "variable", "simulated", "nhanes", "gap", "sdRatio"]
        columns += ["off", "offOnMean", "nSimulated", "nNhanes"]
        table = pd.DataFrame(rows, columns=columns)
        # a group with nobody on one side cannot be compared: shown as "-", not counted as off
        empty = (table["nSimulated"] == 0) | (table["nNhanes"] == 0)
        table.loc[empty, ["off", "offOnMean"]] = False
        return table

    @staticmethod
    def _off_rule():
        low, high = Validation.overTimeSpreadRange
        return (
            f"* = off: the mean differs by more than {Validation.overTimeMeanTolerance:g} NHANES "
            f"standard deviations ({100 * Validation.overTimeShareTolerance:g} percentage points "
            f"for shares),\n  or the simulated spread (SD) is under {low:g} or over {high:g} "
            "times the NHANES one"
        )

    @staticmethod
    def _print_group_table(title, table):
        """Prints one table of _group_table: the means, then the spreads, then the count of cells
        that are off. The rule for "off" is printed under the title."""
        groups = list(dict.fromkeys(table["group"]))
        cells = table.set_index(["variable", "group"])
        width = 16
        header = f"{'':<25}" + "".join([f"{group:>{width}}" for group in groups])
        print(f"\n{title.upper()}")
        print(Validation._off_rule())
        print(header)
        print("mean: simulated mean / NHANES mean")
        labels = {v: (label, d) for v, (label, d) in Validation._OVER_TIME_CONTINUOUS.items()}
        labels.update({v: (label, 0) for v, label in Validation._OVER_TIME_SHARES.items()})
        for variable, (label, decimals) in labels.items():
            scale = 100 if variable in Validation._OVER_TIME_SHARES else 1
            line = f"{label:<25}"
            for group in groups:
                cell = cells.loc[(variable, group)]
                if cell["nSimulated"] == 0 or cell["nNhanes"] == 0:
                    text = "- "
                else:
                    text = f"{scale * cell['simulated']:.{decimals}f}/"
                    text += f"{scale * cell['nhanes']:.{decimals}f}" + (
                        "*" if cell["off"] else " "
                    )
                line += f"{text:>{width}}"
            print(line)
        print("spread: simulated SD / NHANES SD")
        for variable, (label, _) in Validation._OVER_TIME_CONTINUOUS.items():
            line = f"{label:<25}"
            for group in groups:
                ratio = cells.loc[(variable, group), "sdRatio"]
                line += f"{'- ' if np.isnan(ratio) else f'{ratio:.2f} ':>{width}}"
            print(line)
        print(
            f"cells marked *: {int(table['off'].sum())} of {len(table)}; "
            f"off on the mean: {int(table['offOnMean'].sum())}"
        )

    @staticmethod
    def nhanes_over_time_by_group(
        pop=None, nhanesPop=None, nWorkers=5, distributions=False, startYear=1999, endYear=2017
    ):
        """The over time validation by group: people alive at endYear against the NHANES endYear
        comparison population, by age group, by sex, by race, and by sex and age group.
        pop, nhanesPop: the populations of nhanes_over_time_pops for the same startYear and
        endYear; made here when not given.
        Each cell shows the simulated and the NHANES mean (shares in %). A cell is marked * (off)
        when the mean differs by more than overTimeMeanTolerance NHANES standard deviations
        (overTimeShareTolerance for shares), or the simulated SD is outside overTimeSpreadRange
        times the NHANES SD. The standard deviation that scales a gap is the one of the whole
        comparison population.
        Returns the table as a dataframe, one row per variable and group (see _group_table)."""
        if pop is None or nhanesPop is None:
            pop, nhanesPop = Validation.nhanes_over_time_pops(
                nWorkers, distributions, startYear, endYear
            )
        nYears = Validation._over_time_years(startYear, endYear)
        sim = Validation._over_time_frame(pop._people, -1)
        nhanes = Validation._over_time_frame(nhanesPop._people, 0)
        groups = Validation._over_time_groups(lowAge=18 + nYears)
        table = Validation._group_table(sim, nhanes, groups)
        Validation._print_section(
            f"VALIDATION OF VASCULAR RISK FACTORS OVER TIME BY GROUP, {startYear} TO {endYear}"
        )
        print(
            f"simulated: {len(sim)} people alive after {nYears} years; "
            f"NHANES {endYear}: {len(nhanes)}"
        )
        for title in dict.fromkeys(table["table"]):
            Validation._print_group_table(title, table[table["table"] == title])
        return table

    @staticmethod
    def _over_time_years(startYear, endYear):
        """The years between two NHANES survey years (1999, 2001, ..., 2017)."""
        surveyYears = range(1999, 2018, 2)
        if startYear not in surveyYears or endYear not in surveyYears or endYear <= startYear:
            raise ValueError(
                f"startYear and endYear must be NHANES survey years ({surveyYears[0]}, "
                f"{surveyYears[1]}, ..., {surveyYears[-1]}) with startYear before endYear."
            )
        return endYear - startYear

    @staticmethod
    def _in_us_since(nYears):
        """A dataframe filter: US-born, or in the US long enough to have been there nYears ago.
        timeInUS is NHANES DMDYRSUS, bands asked only of the foreign-born (77/99 = refused/don't
        know); it is NaN for the US-born, who must be kept explicitly. The band holding nYears
        and the longer ones are kept, so for 18 years: 15-<20 years and up."""
        bandStarts = [0, 1, 5, 10, 15, 20, 30, 40, 50]  # first year of bands 1 to 9
        lowestBand = max(band for band, start in enumerate(bandStarts, 1) if start <= nYears)
        return lambda x: pd.isna(x["timeInUS"]) or (lowestBand <= x["timeInUS"] <= 9)

    @staticmethod
    def nhanes_over_time_pops(nWorkers=5, distributions=False, startYear=1999, endYear=2017):
        """Returns (pop, nhanesPop), the two populations of the over time validation: NHANES
        startYear adults without a history of stroke or MI advanced to endYear, and the NHANES
        endYear comparison population (ages the advanced adults can reach, US-born or in the US
        since about startYear). Default: 1999 to 2017, ages 36+. See nhanes_over_time."""
        nYears = Validation._over_time_years(startYear, endYear)
        popSize = Validation.overTimePopSize
        # like the Burke2024 cohort, the advanced population excludes people with a history of
        # stroke or MI; a person-level filter, since the seeded priorToSim outcomes only exist on
        # a constructed Person. No prior CV is equivalent: the MI prevalence partition gives every
        # seeded-CV person either a stroke or an MI
        pfSim = PersonFilterFactory.get_person_filter(["adult"])
        pfSim.add_filter(
            filterType="person",
            filterName="noPriorCV",
            filterFunction=lambda x: (
                not x.has_outcome_prior_to_simulation(OutcomeType.CARDIOVASCULAR)
            ),
        )
        pop = PopulationFactory.get_nhanes_population(
            n=popSize,
            year=startYear,
            personFilters=pfSim,
            nhanesWeights=True,
            distributions=distributions,
        )
        pop.advance_parallel(nYears, None, nWorkers)
        # the comparison population is restricted to people who were plausibly in the US at
        # startYear (the advanced cohort cannot gain later immigrants) and to ages the cohort can
        # reach
        pf = PersonFilterFactory.get_person_filter([])
        pf.add_filter(
            filterType="df", filterName="inUsSince", filterFunction=Validation._in_us_since(nYears)
        )
        pf.add_filter(
            filterType="df",
            filterName="lowAge",
            filterFunction=lambda x: x[DynamicRiskFactorsType.AGE.value] >= 18 + nYears,
        )
        nhanesPop = PopulationFactory.get_nhanes_population(
            n=popSize,
            year=endYear,
            personFilters=pf,
            nhanesWeights=True,
            distributions=distributions,
        )
        return pop, nhanesPop

    @staticmethod
    def nhanes_over_time(nWorkers=5, path=None, distributions=False, startYear=1999, endYear=2017):
        """Performs the over time validation of a population against the NHANES sample.
        startYear, endYear: NHANES survey years (1999, 2001, ..., 2017); the text below describes
        the default, 1999 to 2017.
        The advanced 1999 population excludes people with a history of stroke or MI, like the
        Burke2024 cohort; the immigration/age filters apply only to the NHANES 2017 comparison
        population.
        People that died prior to 2017 are not removed from the simulation population, if the
        simulation population is large enough
        and the death models work well, the resulting simulated population from an advancement of
        18 years should be close to the
        NHANES comparison population.
        nWorkers determines the number of cores used
        path=None will result in displaying the figures whereas an actual path will export them to
        that path
        distributions applies to both the simulated 1999 population and the NHANES 2017 comparison
        population
        Returns {"simSummary", "nhanesSummary", "cvRates", "dementiaIncidence", "byGroup",
        "afibIncidence"}: the last-wave distribution summary of the advanced population and of the
        NHANES comparison population, the standardized CV rates and the dementia incidence, the
        table of nhanes_over_time_by_group, and the new AFib cases against GBD (afib_incidence).
        The event rates are printed next to Burke2024 Table 3, and the risk factor table is
        followed by the NHANES 2017 levels Burke2024 quotes."""
        pop, nhanesPop = Validation.nhanes_over_time_pops(
            nWorkers, distributions, startYear, endYear
        )

        Validation._print_section(
            f"VALIDATION OF VASCULAR RISK FACTORS OVER TIME, {startYear} TO {endYear}"
        )
        years = Validation._over_time_years(startYear, endYear)
        pop.plot_vascular_rfs_last_wave(
            nhanesPop,
            path=path,
            labels=(f"NHANES {startYear} simulated {years} years", f"NHANES {endYear}"),
        )
        print(
            f"self: NHANES {startYear} adults simulated {years} years; "
            f"other: NHANES {endYear}, ages {18 + years} and over"
        )
        if endYear == 2017:
            quoted = Burke2024.nhanes2017
            print(
                "NHANES 2017 as Burke 2024 quotes it (Fig 2 text): "
                + ", ".join([f"{rf} {stat} {value:g}" for (rf, stat), value in quoted.items()])
            )
        print(Validation._lipid_trend_note())
        pop.print_lastyear_summary_comparison(nhanesPop)
        Validation._print_section("VALIDATION OF CV EVENT INCIDENCE AND MORTALITY")
        cvRates = pop.get_cv_standardized_rates()
        Validation._print_cv_rates_vs_published(cvRates)
        Validation._print_section("VALIDATION OF DEMENTIA INCIDENCE")
        dementiaIncidence = pop.get_outcome_incidence(OutcomeType.DEMENTIA)
        pop.print_outcome_incidence(outcomeType=OutcomeType.DEMENTIA, summary=dementiaIncidence)
        byGroup = Validation.nhanes_over_time_by_group(
            pop, nhanesPop, startYear=startYear, endYear=endYear
        )
        Validation._print_section("VALIDATION OF NEW AFIB CASES AGAINST GBD (NHANES has no AFib)")
        afibIncidence = Validation.afib_incidence(pop)
        Validation._print_sources(Burke_2024=Burke2024, Rosinger_2017=Rosinger2017, GBD_2019=GBD)
        return {
            "byGroup": byGroup,
            "afibIncidence": afibIncidence,
            "simSummary": pop.get_summary_at_index(-1),
            "nhanesSummary": nhanesPop.get_summary_at_index(-1),
            "cvRates": cvRates,
            "dementiaIncidence": dementiaIncidence,
        }

    @staticmethod
    def nhanes_treatment_effects(sampleSize=2000000, nWorkers=1):
        """This function creates and advances a control and a treated population in order to
        estimate the
        BP medication treatment effect on the MI relative risk and the stroke relative risk.
        The arm with 1 medication added is printed next to the meta-analysis of BP-lowering
        trials that Burke2024 calibrated against, which covers a single added medication.
        Returns {bpMedsAdded: {"strokeRR", "miRR", "strokeRRs", "miRRs"}}, the mean relative risk
        of each arm over its simulations and the individual simulation results."""
        Validation._print_section("VALIDATION OF TREATMENT EFFECTS")
        nYears = 5
        nSimulations = 4
        results = dict()
        # NHANES includes children, so the adult filter is what keeps this an adult treatment
        # effect
        pf = PersonFilterFactory.get_person_filter(["adult"])
        for bpMedsAdded in [1, 2, 3, 4]:
            miRRList = list()
            strokeRRList = list()
            title = f"bpMedsAdded={bpMedsAdded}"
            print(f"\n{title}\n{'-' * len(title)}")
            for i in range(nSimulations):
                td = NhanesTrialDescription(
                    trialType=TrialType.COMPLETELY_RANDOMIZED,
                    blockFactors=list(),
                    sampleSize=sampleSize,
                    duration=nYears,
                    treatmentStrategies=f"{bpMedsAdded}bpMedsAdded",
                    nWorkers=nWorkers,
                    personFilters=pf,
                    year=1999,
                    nhanesWeights=True,
                    distributions=False,
                )
                toa = TrialOutcomeAssessorFactory.get_trial_outcome_assessor()
                tr = Trial(td)
                tr.run()
                tr.analyze(toa)
                strokeRR = tr.results[AnalysisType.RELATIVE_RISK.value]["strokeRR"][0]
                miRR = tr.results[AnalysisType.RELATIVE_RISK.value]["miRR"][0]
                miRRList += [miRR]
                strokeRRList += [strokeRR]
                print(f"\t\tsimulation={i}, strokeRR= {strokeRR:<8.2f}, miRR= {miRR:<8.2f}")
            print(
                f"    average of {nSimulations} simulations: "
                f"strokeRR= {np.mean(strokeRRList):<8.2f}, miRR= {np.mean(miRRList):<8.2f}"
            )
            print(
                f"         sd of {nSimulations} simulations: "
                f"strokeRR= {np.std(strokeRRList):<8.2f}, miRR= {np.std(miRRList):<8.2f}"
            )
            results[bpMedsAdded] = {
                "strokeRR": float(np.mean(strokeRRList)),
                "miRR": float(np.mean(miRRList)),
                "strokeRRs": strokeRRList,
                "miRRs": miRRList,
            }
            if bpMedsAdded == 1:
                Validation._print_treatment_effects_vs_published(results[1])
        Validation._print_sources(Burke_2024=Burke2024)
        return results

    # ==========================================================================
    # The NHANES validation results next to the published values of Burke2024
    # ==========================================================================

    @staticmethod
    def _lipid_trend_note():
        """Why simulated lipids can sit above a later NHANES: the US means fell over time
        (Rosinger2017) and the cohort models have no calendar time."""
        trends = ", ".join(
            f"{quantity} {start} to {end}"
            for quantity, (start, end) in Rosinger2017.lipidTrends.items()
        )
        return (
            "US lipids fell from 1999-2000 to 2013-2014 (Rosinger 2017, adults 20+, age-adjusted, "
            f"mg/dL): {trends}; the models have no calendar time and do not follow this"
        )

    @staticmethod
    def _print_section(title):
        """Prints the title of a section of a validation printout between two long lines."""
        rule = "=" * 80
        print(f"\n{rule}\n{title}\n{rule}")

    @staticmethod
    def _print_sources(**papers):
        """Prints what each source named in the column headers is. papers: header=paper class."""
        print("\nSources")
        for header, paper in papers.items():
            print(f"{header.replace('_', ' ')}: {paper.citation}.")

    @staticmethod
    def _print_side_by_side(title, source, columns, rows, fmt="{:.1f}"):
        """Prints one section of the report: a row per quantity, the published value next to the
        value this run obtained.
        source: the header of the published column, the paper the values are from
        columns: the headers of the columns of this run, one per value of a row
        rows: (quantity, published value, [values of this run]); a published value given as a
              (low, high) tuple is one the paper publishes as a range, None prints as -
        fmt: the format of every number of the section"""
        print(f"\n{title}")
        print("-" * len(title))
        print(f"{'quantity':<44}{source:>14}" + "".join([f"{column:>14}" for column in columns]))
        for quantity, published, values in rows:
            if published is None:
                publishedString = "-"
            elif type(published) is tuple:
                publishedString = f"{fmt.format(published[0])}-{fmt.format(published[1])}"
            else:
                publishedString = fmt.format(published)
            print(
                f"{quantity:<44}{publishedString:>14}"
                + "".join([f"{fmt.format(value):>14}" for value in values])
            )

    # per population of nhanes_baseline_pop: (title, header of the published column, values)
    _PUBLISHED_BASELINE = {
        "2007": [
            (
                "All adults: microsim's NHANES 2007 population as created, next to"
                " Burke 2024 Table 2 (NHANES 2007-2010)",
                "Burke 2024",
                Burke2024.baseline2007,
            ),
            (
                "All adults, treatments: microsim's NHANES 2007 population as created, next to"
                " Kantor 2015 Table 2 (NHANES 2007-2008, ages 20+)",
                "Kantor 2015",
                Kantor2015.baseline2007,
            ),
        ],
        "2013Hypertension": [
            (
                "Adults with hypertension: microsim's NHANES 2013 population as created, next to"
                " Burke 2024 Table 2 (NHANES 2013)",
                "Burke 2024",
                Burke2024.baseline2013Hypertension,
            ),
        ],
    }

    @staticmethod
    def _print_baseline_vs_published(population, metrics):
        """Prints the _baseline_metrics of one population of nhanes_baseline_pop ("2007" or
        "2013Hypertension") next to the published values."""
        for title, source, published in Validation._PUBLISHED_BASELINE[population]:
            Validation._print_side_by_side(
                title,
                source,
                ["microsim"],
                [(quantity, value, [metrics[quantity]]) for quantity, value in published.items()],
            )

    # the Burke2024.cvIncidence entry of each standardized rate that has one
    _PUBLISHED_CV_RATES = {
        (OutcomeType.MI, "all"): "MI incidence, all (per 100,000)",
        (OutcomeType.MI, "black"): "MI incidence, black (per 100,000)",
        (OutcomeType.MI, "white"): "MI incidence, white (per 100,000)",
        (OutcomeType.STROKE, "all"): "stroke incidence, all (per 100,000)",
        (OutcomeType.STROKE, "black"): "stroke incidence, black (per 100,000)",
        (OutcomeType.STROKE, "white"): "stroke incidence, white (per 100,000)",
        (OutcomeType.DEATH, "all"): "mortality, all (per 100,000)",
    }

    @staticmethod
    def _print_cv_rates_vs_published(cvRates):
        """Prints the age-sex standardized rates of Population.get_cv_standardized_rates next to
        the ones of Burke2024 Table 3 (incidence studies, US mortality); - where the paper has no
        value, low-high where it gives a range."""
        groups = ["all", "black", "white"]
        print(
            f"{'standardized rates (per 100,000)':<32}{'simulated':^33}{'Burke 2024 Table 3':^39}"
        )
        print(f"{'':<32}" + "".join([f"{g:>11}" for g in groups] + [f"{g:>13}" for g in groups]))
        for outcomeType, rates in cvRates.items():
            line = f"{outcomeType.value:>32}" + "".join([f"{rates[g]:>11.1f}" for g in groups])
            for group in groups:
                name = Validation._PUBLISHED_CV_RATES.get((outcomeType, group))
                value = Burke2024.cvIncidence[name] if name else None
                if value is None:
                    text = "-"
                elif type(value) is tuple:
                    text = f"{value[0]:.1f}-{value[1]:.1f}"
                else:
                    text = f"{value:.1f}"
                line += f"{text:>13}"
            print(line)

    @staticmethod
    def _print_treatment_effects_vs_published(arm):
        """Prints the relative risks of the arm with 1 BP medication added (its entry of the
        nhanes_treatment_effects results) next to the meta-analysis of BP-lowering trials that
        Burke2024 calibrated against."""
        relativeRisks = {
            "stroke RR, 1 BP medication added": arm["strokeRR"],
            "MI RR, 1 BP medication added": arm["miRR"],
        }
        Validation._print_side_by_side(
            "Relative risk with 1 BP medication added: simulated trial, next to the meta-analysis"
            " of BP-lowering trials used in Burke 2024",
            "meta-analysis",
            ["simulated"],
            [
                (quantity, published, [relativeRisks[quantity]])
                for quantity, published in Burke2024.treatmentEffects.items()
            ],
            fmt="{:.2f}",
        )

    @staticmethod
    def nhanes_burke2024_report(
        baselineResults=None,
        overTimeResults=None,
        treatmentEffectsResults=None,
        path=None,
        nWorkers=5,
        distributions=False,
    ):
        """Prints the results of the NHANES validation next to the values published in Burke2024.

        Each argument is what the corresponding nhanes_* function returns, and any that is None
        is obtained by running that function here. So

            Validation.nhanes_burke2024_report()

        runs the entire NHANES validation and reports on it, whereas passing results that are
        already in hand reports on them without running anything again - which is what the
        arguments are for, since these runs take hours."""
        if baselineResults is None:
            baselineResults = Validation.nhanes_baseline_pop()
        if overTimeResults is None:
            overTimeResults = Validation.nhanes_over_time(
                nWorkers=nWorkers, path=path, distributions=distributions
            )
        if treatmentEffectsResults is None:
            treatmentEffectsResults = Validation.nhanes_treatment_effects()

        print("\n\nTHIS RUN AND BURKE2024")
        print("======================")
        print("The Burke 2024 columns hold the external values the paper validated MICROSIM")
        print("against: survey-weighted NHANES estimates, population-based incidence studies,")
        print("US population mortality, and a meta-analysis of BP-lowering trials.")
        print("Each function names its sources.")
        print("\nThe runs printed here differ from the ones the paper describes: 100,000 people")
        print("rather than 500,000 at baseline and 250,000 over time, 4 simulations rather than")
        print("15 for the treatment effects, and a population advanced over time that excludes")
        print("prior stroke and MI like the paper's but, unlike the paper's, not prior dementia.")

        print("\nEach result is printed next to its published value by the function that")
        print("produces it: nhanes_baseline_pop, nhanes_over_time, nhanes_treatment_effects.")

    @staticmethod
    def nhanes(path=None, compare=True, nWorkers=5, distributions=False):
        """Runs the entire NHANES validation.
        compare=True also prints the results next to the published values of Burke2024, see
        nhanes_burke2024_report.
        distributions applies to the over-time populations, see nhanes_over_time.
        Returns the results of the three validation runs."""
        baselineResults = Validation.nhanes_baseline_pop()
        overTimeResults = Validation.nhanes_over_time(
            nWorkers=nWorkers, path=path, distributions=distributions
        )
        treatmentEffectsResults = Validation.nhanes_treatment_effects()
        if compare:
            Validation.nhanes_burke2024_report(
                baselineResults, overTimeResults, treatmentEffectsResults
            )
        return {
            "baseline": baselineResults,
            "overTime": overTimeResults,
            "treatmentEffects": treatmentEffectsResults,
        }

    @staticmethod
    def cohort_data(dataDir, allChecks=False):
        """Prints the checks of the cohort data behind the cohort models
        (microsim_inputs/cohort/checks.py): each correction with its explanation and its check
        before and after, then the imputation checks. Also saves them in
        microsim_inputs/cohort/built/checks/ as report.txt and, with the plots, as report.html,
        and prints the commands that open the two.
        dataDir is the folder holding the private cohort files; allChecks adds every check of
        the raw data next to the corrected data. Fits nothing and writes no model. Takes about 5
        minutes (the imputation)."""
        # imported here: the cohort checks switch matplotlib to a backend that only saves files
        from microsim_inputs.cohort.build import build

        build(os.path.expanduser(dataDir), checksOnly="imputed", allChecks=allChecks)

    afibAgeGroups = [(18, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 200)]

    @staticmethod
    def _gbd_afib(table, age, gender):
        """A GBD AFib table (GBD.prevalence or GBD.incidence), in percent, for people of the given
        ages and genders: the GBD share of each person's sex and 5-year age group, averaged, so it
        reflects the age and sex mix of those people."""
        shares = table[DynamicRiskFactorsType.AFIB.value]
        low = np.minimum(5 * (np.asarray(age) // 5), 95).astype(int)
        labels = [f"{a}-{a + 4}" if a < 95 else "95+" for a in low]
        sexes = ["male" if g == NHANESGender.MALE.value else "female" for g in gender]
        return 100 * np.mean([shares[sex].get(label, 0.0) for sex, label in zip(sexes, labels)])

    @staticmethod
    def _afib_table(age, gender, value, reference, scale):
        """By age group, for men and for women: the GBD figure for the age and gender mix of the
        rows (reference: GBD.prevalence or GBD.incidence) next to the mean of value, both times
        scale. age, gender, value: one entry per person (or per person and year)."""
        table = {}
        for sex, code in (("men", NHANESGender.MALE.value), ("women", NHANESGender.FEMALE.value)):
            simulated, gbd = [], []
            for low, high in Validation.afibAgeGroups:
                here = (age >= low) & (age < high) & (gender == code)
                simulated.append(scale * value[here].mean() if here.any() else np.nan)
                gbd.append(
                    scale / 100 * Validation._gbd_afib(reference, age[here], gender[here])
                    if here.any()
                    else np.nan
                )
            table[f"{sex}, GBD 2019"], table[f"{sex}, simulation"] = gbd, simulated
        labels = [Validation._age_group_label(low, high) for low, high in Validation.afibAgeGroups]
        return pd.DataFrame(table, index=labels)

    @staticmethod
    def afib_prevalence_at_baseline(pop):
        """The baseline AFib model against GBD 2019: percent with AFib by age group and gender
        in a population as created, before any year is simulated. This is the only clean check
        of that model: it acts once, when a person is created, and nobody enters a simulated
        population later. NHANES has no AFib, so GBD is the comparison. Returns the table."""
        age = np.array([person._age[0] for person in pop._people])
        gender = np.array([int(person._gender) for person in pop._people])
        afib = np.array([float(person._afib[0]) for person in pop._people])
        table = Validation._afib_table(age, gender, afib, GBD.prevalence, 100)
        print("\nShare with AFib when the population is created, by age group (%)")
        print(table.round(1).to_string(na_rep="-"))
        return table

    @staticmethod
    def afib_incidence(pop):
        """The yearly AFib model against GBD 2019: new AFib cases per 100,000 people a year by
        age group and gender over the simulated years of an advanced population. As in GBD, the
        people already with AFib are in the denominator. Returns the table."""
        rows = []  # one per person and simulated year the person started alive
        for person in pop._people:
            afib = np.array(person._afib, dtype=float)
            for i in range(1, len(afib)):
                rows.append((person._age[i - 1], int(person._gender), afib[i] - afib[i - 1]))
        age, gender, new = (np.array(column) for column in zip(*rows))
        table = Validation._afib_table(age, gender, new, GBD.incidence, 1e5)
        print("\nNew AFib cases per 100,000 people a year, by age group")
        print(table.round(0).to_string(na_rep="-"))
        return table

    @staticmethod
    def nhanes_prevalence_by_age(outcomeType=OutcomeType.STROKE, popSize=100000, year=2017):
        """Creates a nationally representative US population (NHANES survey-weighted, adults) and
        prints the baseline prevalence of an outcome by 5-year age group. The population is not
        advanced, so this is the seeded priorToSim prevalence. When GBD.prevalence holds
        rates for the outcome, they are printed next to the simulation: split by gender when the
        reference is gender-stratified, pooled otherwise.
        Returns the prevalence dictionary keyed by age group (by gender then age group when the
        reference is gender-stratified)."""
        print(
            f"\n{outcomeType.value.upper()} PREVALENCE BY AGE GROUP AT BASELINE "
            f"(NHANES {year}, survey-weighted)"
        )
        pop = PopulationFactory.get_nhanes_population(
            n=popSize, year=year, personFilters=None, nhanesWeights=True, distributions=False
        )
        reference = GBD.prevalence.get(outcomeType.value)
        if reference is not None and "male" in reference:
            prevalence = pop.get_prevalence_by_age(outcomeType, groups=True, byGender=True)
            for gender in prevalence.keys():
                print(f"{gender}")
                print(f"{'age group':>12}{'simulation':>14}{'reference':>14}")
                for ageGroup, value in prevalence[gender].items():
                    ref = reference[gender].get(ageGroup)
                    refString = f"{ref:>14.4f}" if ref is not None else f"{'':>14}"
                    print(f"{ageGroup:>12}{value:>14.4f}{refString}")
        else:
            prevalence = pop.get_prevalence_by_age(outcomeType, groups=True)
            print(f"{'age group':>12}{'simulation':>14}{'reference':>14}")
            for ageGroup, value in prevalence.items():
                ref = reference.get(ageGroup) if reference is not None else None
                refString = f"{ref:>14.4f}" if ref is not None else f"{'':>14}"
                print(f"{ageGroup:>12}{value:>14.4f}{refString}")
        return prevalence

    @staticmethod
    def kaiser_baseline_pop(wmhSpecific=True):
        print("\nVALIDATION OF BASELINE SIMULATED POPULATION\n")
        popSize = 500000
        pop = PopulationFactory.get_kaiser_population(
            n=popSize, personFilters=None, wmhSpecific=wmhSpecific
        )
        pop.print_baseline_summary()
        pop.print_wmh_outcome_summary()
        print("\n")
        print(" " * 25, "Reference for Kaiser population...")
        print(" " * 16, "severity proportion")
        print(" " * 25, "-" * 20)
        print(f"{'no  0.707':>31}")
        print(f"{'mild  0.172':>31}")
        print(f"{'moderate  0.038':>31}")
        print(f"{'severe  0.015':>31}")
        print(f"{'unknown  0.069':>31}")
        print("\n")
        print(" " * 21, "SBI proportion")
        print(" " * 25, "-" * 20)
        print(f"{'TRUE  0.044':>31}")

    @staticmethod
    def kaiser_over_time(wmhSpecific=True, nWorkers=1):
        print("\nVALIDATION OF SIMULATED POPULATION OVER TIME\n")
        print(
            "Note: this function will return a dictionary of Pandas dataframes with the "
            "information needed to do a proportional hazards analysis..."
        )
        print("Note: so ensure you will capture the return variable from this function call...")
        print("Note: because this might take a while...")
        popSize = 500000
        pop = PopulationFactory.get_kaiser_population(
            n=popSize, personFilters=None, wmhSpecific=wmhSpecific
        )
        pop.advance(11, nWorkers=nWorkers)
        groupStrings = {
            1: "CT SBI",
            2: "CT WMD",
            3: "CT BOTH",
            0: "CT NONE",
            5: "MRI SBI",
            6: "MRI WMD",
            7: "MRI BOTH",
            4: "MRI NONE",
        }

        ratesRef = {"stroke": 12, "death": 27, "dementia": 11, "mi": 12}
        strokeRates = pop.get_outcome_incidence_rates_at_end_of_wave(
            outcomesTypeList=[OutcomeType.STROKE], wave=3
        )
        dementiaRates = pop.get_outcome_incidence_rates_at_end_of_wave(
            outcomesTypeList=[OutcomeType.DEMENTIA], wave=3
        )
        deathRates = pop.get_outcome_incidence_rates_at_end_of_wave(
            outcomesTypeList=[OutcomeType.DEATH], wave=3
        )
        miRates = pop.get_outcome_incidence_rates_at_end_of_wave(
            outcomesTypeList=[OutcomeType.MI], wave=3
        )
        rates = {
            "stroke": strokeRates,
            "dementia": dementiaRates,
            "death": deathRates,
            "mi": miRates,
        }
        print(" " * 12, "Printing outcome incidence rates at the end of year 4...")
        print(" " * 12, "References: a Microsim simulation with all WMH-related models.\n")
        print(" " * 12, "Outcome     Reference     Simulation")
        print(" " * 12, "-" * 40)
        for outcome in rates.keys():
            print(
                " " * 10
                + f"{outcome:>10}"
                + f"{ratesRef[outcome]:>14.1f} "
                + f"{rates[outcome]:>14.1f}"
            )

        print("\n")
        print(
            " " * 12,
            "Printing outcome incidence rates by SCD group and modality at the end of year 11...",
        )
        print(
            " " * 12,
            "References: Stroke-Kent2021, Wang2024, Mortality-Clancy2025, Dementia-Kent2022, "
            "MI-no available publication.\n",
        )
        print(" " * 12, "Mortality rates")
        print(" " * 12, "-" * 40)
        deathRatesRef = {1: 61.5, 2: 63.8, 3: 84.9, 0: 18.2, 5: 49.2, 6: 28.5, 7: 53.7, 4: 14.0}
        deathMinCiRef = {1: 59.1, 2: 62.6, 3: 80.9, 0: 17.8, 5: 45.1, 6: 27.6, 7: 48.8, 4: 13.4}
        deathMaxCiRef = {1: 63.9, 2: 65.1, 3: 89.2, 0: 18.5, 5: 53.6, 6: 29.4, 7: 59.0, 4: 14.6}
        deathRates = pop.get_outcome_incidence_rates_by_scd_and_modality_at_end_of_wave(
            outcomesTypeList=[OutcomeType.DEATH], wave=3
        )
        deathRatesList = list()
        print("     Group                  Reference     Simulation")
        for group in deathRatesRef.keys():
            deathRatesList += [
                [
                    f"{groupStrings[group]:>10} ",
                    f"{deathRatesRef[group]:>10.1f} "
                    f"({deathMinCiRef[group]:>5.1f} - {deathMaxCiRef[group]:>4.1f} ) ",
                    f"{deathRates[group]:>14.1f}",
                ]
            ]
            print(
                f"{groupStrings[group]:>10} " + f"{deathRatesRef[group]:>10.1f} "
                f"({deathMinCiRef[group]:>5.1f} - {deathMaxCiRef[group]:>4.1f} ) "
                + f"{deathRates[group]:>14.1f}"
            )
        print("\n")
        print(" " * 12, "Stroke rates")
        print(" " * 12, "-" * 40)
        strokeRatesRef = {1: 36.6, 2: 28.5, 3: 47.4, 0: 8.2, 5: 31.2, 6: 13.0, 7: 34.5, 4: 4.8}
        strokeMinCiRef = {1: 34.9, 2: 27.7, 3: 44.5, 0: 8.0, 5: 28.0, 6: 12.4, 7: 30.6, 4: 4.5}
        strokeMaxCiRef = {1: 38.4, 2: 29.3, 3: 50.5, 0: 8.4, 5: 34.6, 6: 13.6, 7: 38.7, 4: 5.2}
        strokeRates = pop.get_outcome_incidence_rates_by_scd_and_modality_at_end_of_wave(
            outcomesTypeList=[OutcomeType.STROKE], wave=3
        )
        strokeRatesList = list()
        print("     Group                  Reference     Simulation")
        for group in strokeRatesRef.keys():
            strokeRatesList += [
                [
                    f"{groupStrings[group]:10} ",
                    f"{strokeRatesRef[group]:>4.1f} "
                    f"({strokeMinCiRef[group]:>5.1f} - {strokeMaxCiRef[group]:>4.1f} ) ",
                    f"{strokeRates[group]:<4.1f}",
                ]
            ]
            print(
                f"{groupStrings[group]:>10} " + f"{strokeRatesRef[group]:>10.1f} "
                f"({strokeMinCiRef[group]:>5.1f} - {strokeMaxCiRef[group]:>4.1f} ) "
                + f"{strokeRates[group]:>14.1f}"
            )
        print("\n")
        print(" " * 12, "MI rates")
        print(" " * 12, "-" * 40)
        miRates = pop.get_outcome_incidence_rates_by_scd_and_modality_at_end_of_wave(
            outcomesTypeList=[OutcomeType.MI], wave=3
        )
        print("     Group                                Simulation")
        miRatesList = list()
        for group in groupStrings.keys():
            miRatesList += [[f"{groupStrings[group]:>10} ", f"{miRates[group]:>14.1f}"]]
            print(f"{groupStrings[group]:>10} " + f"{miRates[group]:>41.1f}")
        print("\n")
        print(" " * 12, "Dementia rates")
        print(" " * 12, "-" * 40)
        dementiaRatesRef = {1: 32.8, 2: 37.7, 3: 51.6, 0: 6.7, 5: 16.6, 6: 9.6, 7: 19.1, 4: 2.9}
        dementiaMinCiRef = {1: 31.0, 2: 36.7, 3: 48.3, 0: 6.5, 5: 14.2, 6: 9.1, 7: 16.2, 4: 2.7}
        dementiaMaxCiRef = {1: 34.6, 2: 38.7, 3: 55.1, 0: 6.9, 5: 19.3, 6: 10.1, 7: 22.4, 4: 3.3}
        dementiaRates = pop.get_outcome_incidence_rates_by_scd_and_modality_at_end_of_wave(
            outcomesTypeList=[OutcomeType.DEMENTIA], wave=3
        )
        dementiaRatesList = list()
        print("     Group                  Reference     Simulation")
        for group in dementiaRatesRef.keys():
            dementiaRatesList += [
                [
                    f"{groupStrings[group]:>10} ",
                    f"{dementiaRatesRef[group]:>10.1f} "
                    f"({dementiaMinCiRef[group]:>5.1f} - {dementiaMaxCiRef[group]:>4.1f} ) ",
                    f"{dementiaRates[group]:>14.1f}",
                ]
            ]
            print(
                f"{groupStrings[group]:>10} " + f"{dementiaRatesRef[group]:>10.1f} "
                f"({dementiaMinCiRef[group]:>5.1f} - {dementiaMaxCiRef[group]:>4.1f} ) "
                + f"{dementiaRates[group]:>14.1f}"
            )

        # obtain data for the stroke survival analysis, see figure 1 in Kent2021
        strokeInfo = pop.get_outcome_survival_info(
            outcomesTypeList=[OutcomeType.STROKE],
            personFunctionsList=[
                lambda x: x.get_scd_group(),
                lambda x: x.get_wmh_severity_by_modality_group(),
            ],
        )
        strokeDf = pd.DataFrame(
            strokeInfo, columns=["time", "event", "sbiwmhGroup", "severityGroup"]
        )

        miInfo = pop.get_outcome_survival_info(
            outcomesTypeList=[OutcomeType.MI],
            personFunctionsList=[
                lambda x: x.get_scd_group(),
                lambda x: x.get_wmh_severity_by_modality_group(),
            ],
        )
        miDf = pd.DataFrame(miInfo, columns=["time", "event", "sbiwmhGroup", "severityGroup"])

        # obtain data for the dementia survival analysis, see figure 2 in Kent2023
        dementiaInfo = pop.get_outcome_survival_info(
            outcomesTypeList=[OutcomeType.DEMENTIA],
            personFunctionsList=[
                lambda x: x.get_wmh_severity_by_modality_group(),
                lambda x: int(x.get_outcome_item_first(OutcomeType.WMH, "sbi")),
                lambda x: int(x.get_outcome_item_first(OutcomeType.WMH, "wmh")),
            ],
        )
        dementiaDf = pd.DataFrame(
            dementiaInfo, columns=["time", "event", "severityGroup", "sbi", "wmh"]
        )

        deathInfo = pop.get_outcome_survival_info(
            outcomesTypeList=[OutcomeType.DEATH],
            personFunctionsList=[
                lambda x: x.get_wmh_severity_by_modality_group(),
                lambda x: int(x.get_outcome_item_first(OutcomeType.WMH, "sbi")),
                lambda x: int(x.get_outcome_item_first(OutcomeType.WMH, "wmh")),
            ],
        )
        deathDf = pd.DataFrame(deathInfo, columns=["time", "event", "severityGroup", "sbi", "wmh"])

        return {"death": deathDf, "mi": miDf, "stroke": strokeDf, "dementia": dementiaDf}

    @staticmethod
    def kaiser(wmhSpecific=True, nWorkers=1):
        Validation.kaiser_baseline_pop(wmhSpecific=wmhSpecific)
        dfs = Validation.kaiser_over_time(wmhSpecific=wmhSpecific, nWorkers=nWorkers)
        return dfs

    # ==========================================================================
    # State populations against the projection CSVs they are built from
    # ==========================================================================

    # the variables a state projection is broken down by
    stateProjectionVariables = [
        "ageGroup",
        StaticRiskFactorsType.RACE_ETHNICITY.value,
        StaticRiskFactorsType.GENDER.value,
        StaticRiskFactorsType.EDUCATION.value,
        StaticRiskFactorsType.SMOKING_STATUS.value,
        DynamicRiskFactorsType.ANY_PHYSICAL_ACTIVITY.value,
    ]

    @staticmethod
    def _state_cells(pop):
        """Describes each person of a state population in the same terms as its projection CSV,
        so the two can be counted cell by cell: one row per person, one column per projection
        variable, baseline age replaced by its 5-year age group, every value as the integer code
        the CSV uses."""
        ages = pop.get_attr_baseline(DynamicRiskFactorsType.AGE.value)
        cells = pd.DataFrame(
            {"ageGroup": [PopulationFactory.get_ageGroup_from_age(age) for age in ages]}
        )
        for rf in [
            StaticRiskFactorsType.RACE_ETHNICITY.value,
            StaticRiskFactorsType.GENDER.value,
            StaticRiskFactorsType.EDUCATION.value,
            StaticRiskFactorsType.SMOKING_STATUS.value,
        ]:
            cells[rf] = pop.get_attr(rf)
        cells[DynamicRiskFactorsType.ANY_PHYSICAL_ACTIVITY.value] = pop.get_attr_baseline(
            DynamicRiskFactorsType.ANY_PHYSICAL_ACTIVITY.value
        )
        return cells.astype(int)

    @staticmethod
    def _state_category_label(variable, code):
        """Returns a readable name for a category of a state projection variable."""
        if variable == "ageGroup":
            first, last = PopulationFactory.get_age_range_from_ageGroup(code)
            return f"{first}+" if last is None else f"{first}-{last}"
        enums = {
            StaticRiskFactorsType.RACE_ETHNICITY.value: RaceEthnicity,
            StaticRiskFactorsType.GENDER.value: NHANESGender,
            StaticRiskFactorsType.EDUCATION.value: Education,
            StaticRiskFactorsType.SMOKING_STATUS.value: SmokingStatus,
        }
        if variable in enums:
            return enums[variable](code).name.lower().replace("_", " ")
        return "yes" if code else "no"

    @staticmethod
    def _state_baseline_results(state, year, samplingRate):
        """Builds the population of a state and compares its make-up at baseline with the
        projection CSV it was built from, over the variables the projection is broken down by.
        Each variable is compared on its own, as the proportion of people per category, and all of
        them jointly, cell by cell: the largest difference between a cell's people and its
        n*samplingRate.
        Returns {"state", "year", "samplingRate", "expectedN", "n", "nCells", "maxCellError",
        "marginals": {variable: DataFrame of the projection proportion, the population proportion
        and their difference}}."""
        projection = pd.read_csv(PopulationFactory.get_state_projection_path(year, state))
        pop = PopulationFactory.get_state_population(
            year=year, personFilters=None, state=state, samplingRate=samplingRate
        )
        variables = Validation.stateProjectionVariables
        # outer join, so a cell the population has but the projection lacks would show as an error
        joint = pd.concat(
            [
                projection.set_index(variables)["n"] * samplingRate,
                Validation._state_cells(pop).groupby(variables).size(),
            ],
            axis=1,
            keys=["expected", "population"],
        ).fillna(0)
        marginals = dict()
        for variable in variables:
            counts = joint.groupby(level=variable).sum()
            marginal = pd.DataFrame(
                {
                    "projection": counts["expected"] / counts["expected"].sum(),
                    "population": counts["population"] / counts["population"].sum(),
                }
            )
            marginal["difference"] = marginal["population"] - marginal["projection"]
            marginals[variable] = marginal
        return {
            "state": state,
            "year": year,
            "samplingRate": samplingRate,
            "expectedN": float(joint["expected"].sum()),
            "n": int(joint["population"].sum()),
            "nCells": len(joint),
            "maxCellError": float((joint["population"] - joint["expected"]).abs().max()),
            "marginals": marginals,
        }

    @staticmethod
    def state_baseline_pop(state="OH", year=2025, samplingRate=0.01):
        """Prints and returns how a state population at baseline compares with its projection."""
        results = Validation._state_baseline_results(state, year, samplingRate)
        Validation.print_states_baseline_pop({state: results})
        return results

    @staticmethod
    def states_baseline_pop(year=2025, peoplePerState=20000, states=("VT", "KY", "CA")):
        """Runs state_baseline_pop on several states, printing them in one report rather than one
        per state, see print_states_baseline_pop. Each state is built at the rate that gives it
        about peoplePerState people, so every state is checked with the same precision. The
        default states are the smallest (VT), the median (KY) and the largest (CA) of the 2025
        projections; states=None runs every projection of the year.
        Returns {state: what state_baseline_pop returns}."""
        if states is None:
            states = PopulationFactory.get_state_projection_states(year)
        print(
            f"\nBuilding {len(states)} state population(s) of about {peoplePerState:,} people "
            "each..."
        )
        results = dict()
        for state in states:
            path = PopulationFactory.get_state_projection_path(year, state)
            total = pd.read_csv(path)["n"].sum()
            results[state] = Validation._state_baseline_results(
                state, year, min(1.0, peoplePerState / total)
            )
        Validation.print_states_baseline_pop(results)
        return results

    @staticmethod
    def _largest_difference(marginal):
        """Returns the category code of a marginal with the largest |population proportion -
        projection proportion| and that difference."""
        code = marginal["difference"].abs().idxmax()
        return code, abs(marginal.loc[code, "difference"])

    @staticmethod
    def print_states_baseline_pop(results):
        """Prints how the make-up of state populations compares with their projections: one
        summary row per state, then, for every state, every category of every variable.
        results: what states_baseline_pop returns, or {state: what state_baseline_pop returns}"""
        year = next(iter(results.values()))["year"]
        title = f"VALIDATION OF {year} STATE POPULATIONS AGAINST THEIR PROJECTIONS"
        print(f"\n{title}")
        print("=" * len(title))
        print("Each population at baseline vs its projection CSV.\n")
        print(
            "  worst row       largest |built - target| of any single row of the state "
            "projection CSV"
        )
        print(
            "                  (a row's target is usually a fraction, eg 12.3, so it gets 12 or "
            "13 people;"
        )
        print("                  worst row is always below 1, and just below 1 is normal)")
        print(
            "  worst category  largest |population proportion - projection proportion| of any "
            "single category"
        )
        print(
            "  difference      in the state tables below: population proportion - projection "
            "proportion"
        )
        people = "(# of people)"
        header = [
            f"{'':<5}{'target':>16}{'built':>16}{'worst row':>16}   worst category",
            f"{'state':<5}{people:>16}{people:>16}{people:>16}   "
            "(largest difference of proportions)",
        ]
        rows = list()
        for state, result in results.items():
            variable = max(
                result["marginals"],
                key=lambda v: Validation._largest_difference(result["marginals"][v])[1],
            )
            code, difference = Validation._largest_difference(result["marginals"][variable])
            rows.append(
                f"{state:<5}{result['expectedN']:>16,.0f}"
                f"{result['n']:>16,}{result['maxCellError']:>16.2f}   {difference:.5f}  "
                f"{variable}: "
                f"{Validation._state_category_label(variable, code)}"
            )
        print()
        for line in header:
            print(line)
        print("-" * max(len(line) for line in header + rows))
        for row in rows:
            print(row)
        for state, result in results.items():
            heading = f"{state}: {result['n']:,} people, {result['nCells']} projection rows"
            print(f"\n{heading}")
            print("-" * len(heading))
            print(f"  {'':<26}{'projection':>14}{'population':>14}{'difference':>14}")
            for variable, marginal in result["marginals"].items():
                print(f"  {variable}")
                for code, row in marginal.iterrows():
                    print(
                        f"    {Validation._state_category_label(variable, code):<24}"
                        f"{row['projection']:>14.4f}{row['population']:>14.4f}"
                        f"{row['difference']:>+14.5f}"
                    )
