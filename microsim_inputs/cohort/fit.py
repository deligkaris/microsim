"""The yearly models and how they are fit on pairs of cohort visits.

One year:  y(t+1) = rho * y(t) + (1 - rho) * target(t) + noise
A pair of visits n years apart is n of these steps in a row, so pairs with different gaps
identify rho. Every model has: own last value, own history mean, age, gender, race, smoking.
The equations are in risk_factors/claude.md."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar, nnls
from scipy.stats import norm

LOGGED = ["sbp", "dbp", "hdl", "trig", "creatinine"]  # modelled on the log scale

# Every model has: own last value, own history mean, age, gender, race, smoking.
# knots: ages where the age slope may change. genderAge: the age terms also enter multiplied by
# gender.
MODELS = {
    "a1c": {},
    "hdl": {},
    "totChol": {},
    "bmi": {},
    "ldl": {},
    "trig": {},
    "waist": {},
    "creatinine": {},
    "sbp": {"genderAge": True},
    "dbp": {"knots": [45]},
    "statin": {},
    "anyPhysicalActivity": {"knots": [70]},
    "antiHypertensiveCount": {},
}
MAXGAP, MINGAP = 10, 0.25
GENDER_AGE = False  # set per model in the fit loop


def cap(s):
    """s with its first letter in upper case."""
    return s[0].upper() + s[1:]


def lagName(v):
    """Coefficient name of v's last value."""
    return "logLag" + cap(v) if v in LOGGED else "lag" + cap(v)


def meanName(v):
    """Coefficient name of v's history mean."""
    return "mean" + cap(lagName(v))


def buildPairs(d, v):
    """Consecutive visits where v was MEASURED at both ends; the other terms come from the start
    visit."""
    o = d[d["obs" + cap(v)]]
    nxt = o.groupby("id")[[lagName(v), "age"]].shift(-1)
    p = o.assign(yEnd=nxt[lagName(v)], ageEnd=nxt["age"]).dropna(subset=["yEnd"])
    p["gap"] = p.ageEnd - p.age
    p = p[p.gap.between(MINGAP, MAXGAP)].copy()
    p["n"] = np.maximum(1, p.gap.round()).astype(int)  # yearly steps microsim would take
    return p.reset_index(drop=True)


def _baseStaticDesign(p, v):
    """Terms that stay fixed over the gap. Returns matrix, names, and the study dummy names."""
    cols = {"Intercept": np.ones(len(p))}
    for lev in ["1", "2"]:
        cols[f"smokingStatus[T.{lev}]"] = (p.smokingStatus.astype(str) == lev).to_numpy(float)
    for lev in ["3", "4", "5"]:
        cols[f"raceEthnicity[T.{lev}]"] = (p.raceEthnicity.astype(str) == lev).to_numpy(float)
    cols["gender"] = p.gender.to_numpy(float)
    cols[meanName(v)] = p[meanName(v)].to_numpy(float)
    studies = sorted(p.study.unique())[1:]  # first study = reference; averaged out at export
    for s in studies:
        cols["study_" + s] = (p.study == s).to_numpy(float)
    return np.column_stack(list(cols.values())), list(cols), ["study_" + s for s in studies]


def _lineAgeTerms(age, knots):
    """Age as a straight line, plus one column per knot for the change of slope after it."""
    return np.column_stack([age] + [np.clip(age - k, 0, None) for k in knots])


def ageNames(knots):
    """Coefficient names of the age columns of _lineAgeTerms, with the x gender ones when
    GENDER_AGE is on."""
    names = ["age"] + [f"after{k}Age" for k in knots]
    return names + [k + "#gender" for k in names] if GENDER_AGE else names


def agePath(p, rho, knots):
    """(1-rho) * sum_k rho^(n-k) h(age_k): the age terms as the yearly chain accumulates them."""
    n, a0, step = p.n.to_numpy(), p.age.to_numpy(float), (p.gap / p.n).to_numpy(float)
    out = np.zeros((len(p), 1 + len(knots)))
    for k in range(1, n.max() + 1):
        live = n >= k
        out[live] += (rho ** (n[live] - k))[:, None] * ageTerms(a0[live] + k * step[live], knots)
    out *= 1 - rho
    return np.column_stack([out, out * p.gender.to_numpy(float)[:, None]]) if GENDER_AGE else out


def fitAR(p, v, knots=(), verbose=True, meanAtOne=False):
    """y_k = rho*y_(k-1) + (1-rho)*target_k + noise, fit through gaps of n yearly steps.
    meanAtOne fixes the own history mean's weight in the target at 1 (used when that weight
    comes out above 1)."""
    Z, zNames, studyNames = staticDesign(p, v)
    y0, y1, n = p[lagName(v)].to_numpy(float), p.yEnd.to_numpy(float), p.n.to_numpy()
    ownMean = Z[:, zNames.index(meanName(v))]
    if meanAtOne:
        Z = np.delete(Z, zNames.index(meanName(v)), axis=1)
        zNames = [k for k in zNames if k != meanName(v)]
    names = zNames + ageNames(knots)

    def solve(rho, w):
        """For a given rho everything else is weighted least squares. Returns (coefficients,
        residuals, design matrix)."""
        X = np.column_stack([(1 - rho**n)[:, None] * Z, agePath(p, rho, knots)])
        r = y1 - rho**n * y0 - (1 - rho**n) * ownMean * meanAtOne
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], r * sw, rcond=None)[0]
        return beta, r - X @ beta, X

    def fit(w):
        """The rho that minimises the weighted sum of squared residuals."""
        return minimize_scalar(
            lambda rho: np.sum(w * solve(rho, w)[1] ** 2),
            bounds=(0.001, 0.999),
            method="bounded",
            options={"xatol": 1e-4},
        ).x

    def variance(rho, e):
        """Residual variance by gap, A*(1 - rho^2n) + B. Returns (A, B)."""
        return nnls(np.column_stack([1 - rho ** (2 * n), np.ones(len(n))]), e**2)[0]

    w = np.ones(len(p))
    rho = fit(w)
    for _ in range(2):  # longer gaps are noisier: reweight, refit
        A, B = variance(rho, solve(rho, w)[1])
        w = 1 / (A * (1 - rho ** (2 * n)) + B)
        w /= w.mean()
        rho = fit(w)
    beta, e, X = solve(rho, w)
    A, B = variance(rho, e)
    cov = np.linalg.inv((X * w[:, None]).T @ X) * np.sum(w * e**2) / (len(e) - X.shape[1])
    if not meanAtOne and beta[names.index(meanName(v))] > 1:
        # own lag + own mean weights above 1 in total make the yearly chain run away:
        # hold the mean at 1
        return fitAR(p, v, knots, verbose, meanAtOne=True)
    if meanAtOne:
        names, beta = names + [meanName(v)], np.append(beta, 1.0)
        cov = np.pad(cov, ((0, 1), (0, 1)))
    out = {
        "rf": v,
        "rho": rho,
        "sigma": np.sqrt(A * (1 - rho**2) + B),  # SD of a one-year step
        "beta": dict(zip(names, beta)),
        "se": dict(zip(names, np.sqrt(np.diag(cov)))),
        "studyNames": studyNames,
        "studyShare": {s: float((p.study == s[6:]).mean()) for s in studyNames},
        "nPairs": len(p),
        "nPersons": int(p.id.nunique()),
        "resid": e,
        "knots": list(knots),
        "r2": 1 - np.sum(e**2) / np.sum((y1 - y1.mean()) ** 2),
        "sdY": float(y1.std()),
    }
    if verbose:
        print(
            f"{v:>22}: rho {rho:.3f} sigma {out['sigma']:.4g} R2 {out['r2']:.3f} "
            f"own mean {beta[names.index(meanName(v))]:.2f} pairs {len(p):,} knots {knots}"
        )
    return out


def toSpec(fit, v):
    """One-year step in the spec's form: own last value gets rho, everything else (1-rho)*beta."""
    rho, b, se = fit["rho"], fit["beta"], fit["se"]
    co = {k: (1 - rho) * x for k, x in b.items() if not k.startswith("study_")}
    # average study
    co["Intercept"] += (1 - rho) * sum(fit["studyShare"][s] * b[s] for s in fit["studyNames"])
    co[lagName(v)] = rho
    ses = {k: (1 - rho) * se[k] for k in co if k in se}
    ses[lagName(v)] = float("nan")
    return {
        "coefficients": co,
        "coefficient_standard_errors": ses,
        "residual_mean": 0.0,
        "residual_standard_deviation": float(fit["sigma"]),
    }


def fitProbitChain(p, v, knots=(), verbose=True):
    """Yearly on/off chain: P(on next year) = Phi(a + b*on + target); n-year gaps = n chained
    steps."""
    Z, zNames, studyNames = staticDesign(p, v)
    names = zNames + ["age"] + [f"after{k}Age" for k in knots] + [lagName(v)]
    y0, y1 = p[lagName(v)].to_numpy(float), p.yEnd.to_numpy(float)
    n, a0, step = p.n.to_numpy(), p.age.to_numpy(float), (p.gap / p.n).to_numpy(float)
    mu, sd = Z.mean(0), Z.std(0)
    mu[0], sd[0] = 0, 1  # standardise for the optimiser, intercept untouched
    Zs = (Z - mu) / sd
    groups = [(k, np.flatnonzero(n == k)) for k in np.unique(n)]

    def negLogLik(theta):
        """Minus the mean log likelihood of the end states, and its gradient."""
        total, grad = 0.0, np.zeros(len(theta))
        for k, i in groups:
            prob, G = y0[i].copy(), np.zeros((len(i), len(theta)))
            for j in range(1, k + 1):
                X = np.column_stack([Zs[i], (ageTerms(a0[i] + j * step[i], knots) - 50) / 20])
                eta = X @ theta[:-1]
                F0, F1, f0, f1 = (
                    norm.cdf(eta),
                    norm.cdf(eta + theta[-1]),
                    norm.pdf(eta),
                    norm.pdf(eta + theta[-1]),
                )
                d = prob * f1 + (1 - prob) * f0
                G = G * (F1 - F0)[:, None]
                G[:, :-1] += d[:, None] * X
                G[:, -1] += prob * f1
                prob = prob * F1 + (1 - prob) * F0
            prob = np.clip(prob, 1e-10, 1 - 1e-10)
            total -= np.sum(np.where(y1[i] == 1, np.log(prob), np.log(1 - prob)))
            grad -= ((y1[i] - prob) / (prob * (1 - prob))) @ G
        return total / len(p), grad / len(p)

    start = np.zeros(len(names))
    start[0], start[-1] = -1.5, 3.0
    res = minimize(
        negLogLik, start, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 4000}
    )
    t = res.x
    nz, nk = Z.shape[1], 1 + len(knots)
    beta = np.empty(len(names))
    beta[:nz] = t[:nz] / sd
    beta[nz : nz + nk] = t[nz : nz + nk] / 20
    beta[-1] = t[-1]
    beta[0] = t[0] - np.sum(t[1:nz] * mu[1:] / sd[1:]) - 50 / 20 * np.sum(t[nz : nz + nk])
    out = {
        "rf": v,
        "beta": dict(zip(names, beta)),
        "studyNames": studyNames,
        "knots": list(knots),
        "studyShare": {s: float((p.study == s[6:]).mean()) for s in studyNames},
        "nPairs": len(p),
        "nPersons": int(p.id.nunique()),
        "negLogLik": res.fun,
        "converged": bool(res.success),
    }
    if verbose:
        print(
            f"{v:>22}: stay-on shift {beta[-1]:.2f} negLogLik {res.fun:.4f} "
            f"converged {res.success} pairs {len(p):,}"
        )
    return out


def fitOnsetChain(p, v, knots=(), byGender=False):
    """A state that never switches off (AFib): P(on next year | off) = Phi(score), fit on pairs
    starting off; over a gap of n years P(still off) = product of the yearly (1 - Phi(score)),
    with age advancing each year. The score has the fixed terms (no own history mean: it is 0
    for everyone who is off), age as a line with a change of slope at each knot, and with
    byGender each age term also times gender (1 men, 2 women, as in microsim's inputs)."""
    Z, zNames, studyNames = _baseStaticDesign(p, v)
    Z = np.delete(Z, zNames.index(meanName(v)), axis=1)
    zNames = [k for k in zNames if k != meanName(v)]
    ageNames = ["age"] + [f"after{k}Age" for k in knots]
    names = zNames + ageNames + ([k + "#gender" for k in ageNames] if byGender else [])
    y1, gender = p.yEnd.to_numpy(float), p.gender.to_numpy(float)
    n, a0, step = p.n.to_numpy(), p.age.to_numpy(float), (p.gap / p.n).to_numpy(float)

    def design(rows, age):
        """The score's columns for the given rows at the given ages; age terms are centred at
        60 and in decades for the optimiser."""
        A = np.column_stack([(age - 60) / 10] + [np.clip(age - k, 0, None) / 10 for k in knots])
        parts = [Z[rows], A] + ([A * gender[rows, None]] if byGender else [])
        return np.column_stack(parts)

    def negLogLik(theta):
        """Minus the log likelihood of the end states, and its gradient."""
        logOff, G = np.zeros(len(p)), np.zeros((len(p), len(theta)))
        for j in range(1, n.max() + 1):
            live = np.flatnonzero(n >= j)
            X = design(live, a0[live] + j * step[live])
            eta = X @ theta
            off = np.clip(norm.sf(eta), 1e-300, None)
            logOff[live] += np.log(off)
            G[live] -= (norm.pdf(eta) / off)[:, None] * X
        stillOff = np.exp(logOff)
        on = np.clip(1 - stillOff, 1e-12, None)
        total = -np.sum(np.where(y1 == 1, np.log(on), logOff))
        return total, -(np.where(y1 == 1, -stillOff / on, 1.0)[:, None] * G).sum(0)

    start = np.zeros(len(names))
    start[0] = -2.5
    res = minimize(
        negLogLik, start, jac=True, method="L-BFGS-B", options={"maxiter": 4000, "maxfun": 8000}
    )
    # back to age in years: the centring at 60 moves into the intercept and the gender term
    beta = dict(zip(names, res.x))
    for name in names[len(zNames) :]:
        beta[name] /= 10
    beta["Intercept"] -= 60 * beta["age"]
    if byGender:
        beta["gender"] -= 60 * beta["age#gender"]
    return {
        "rf": v,
        "beta": beta,
        "studyNames": studyNames,
        "knots": list(knots),
        "studyShare": {s: float((p.study == s[6:]).mean()) for s in studyNames},
        "nPairs": len(p),
        "nPersons": int(p.id.nunique()),
        "negLogLik": res.fun,
        "converged": bool(res.success),
    }


def fitCountChain(p, v, knots=(), top=5, verbose=True, sumToOne=False, start=None):
    """Yearly count chain as microsim draws it: next = round(prediction + N(0, sd)), floored at 0.
    Maximum likelihood over n-year gaps (counts above `top` are treated as `top`).
    sumToOne ties the own history mean's weight to 1 - own count weight (used when the two
    weights come out above 1 in total)."""
    Z, zNames, studyNames = staticDesign(p, v)
    ownMean = Z[:, zNames.index(meanName(v))].copy()
    if sumToOne:
        Z[:, zNames.index(meanName(v))] = 0.0  # its weight is no longer free
    names = zNames + ["age"] + [f"after{k}Age" for k in knots] + [lagName(v)]
    c0 = np.minimum(p[lagName(v)].to_numpy(), top).astype(int)
    c1 = np.minimum(p.yEnd.to_numpy(), top).astype(int)
    n, a0, step = p.n.to_numpy(), p.age.to_numpy(float), (p.gap / p.n).to_numpy(float)
    mu, sd = Z.mean(0), Z.std(0)
    mu[0], sd[0] = 0, 1
    sd[sd == 0] = 1  # the tied mean's emptied column
    Zs = (Z - mu) / sd
    groups = [(k, np.flatnonzero(n == k)) for k in np.unique(n)]
    states = np.arange(top + 1.0)
    cuts = np.concatenate([[-np.inf], states[:-1] + 0.5, [np.inf]])  # rounding boundaries

    def negLogLik(theta):
        """Minus the mean log likelihood of the end counts, and its gradient."""
        coef, b, s = theta[:-2], theta[-2], np.exp(theta[-1])
        total, grad = 0.0, np.zeros(len(theta))
        for k, i in groups:
            m = len(i)
            Xs, Ps, dLp, dS = [], [], [], []
            for j in range(1, k + 1):
                X = np.column_stack([Zs[i], (ageTerms(a0[i] + j * step[i], knots) - 50) / 20])
                # count, or count - mean when tied
                own = states[None, :] - sumToOne * ownMean[i][:, None]
                # person x current count
                lp = (X @ coef + sumToOne * ownMean[i])[:, None] + b * own
                # person x current x boundary
                u = (cuts[None, None, :] - lp[:, :, None]) / s
                pdf, cdf = norm.pdf(u), norm.cdf(u)
                upd = np.where(np.isfinite(u), u, 0.0) * pdf
                Xs.append(X)
                # person x current x next; never exactly 0
                Ps.append(np.diff(cdf, axis=2) + 1e-9)
                dLp.append(-np.diff(pdf, axis=2) / s)
                dS.append(-np.diff(upd, axis=2) / s)
            fwd = [np.eye(top + 1)[c0[i]]]
            for j in range(k):
                fwd.append(np.einsum("ic,icd->id", fwd[-1], Ps[j]))
            lik = fwd[-1][np.arange(m), c1[i]]
            total -= np.sum(np.log(lik))
            back = np.eye(top + 1)[c1[i]]
            for j in range(k - 1, -1, -1):
                # d logLik / d prediction
                w = fwd[j] * np.einsum("icd,id->ic", dLp[j], back) / lik[:, None]
                grad[:-2] -= w.sum(1) @ Xs[j]
                grad[-2] -= np.sum(w * (states[None, :] - sumToOne * ownMean[i][:, None]))
                grad[-1] -= (
                    np.sum(fwd[j] * np.einsum("icd,id->ic", dS[j], back) / lik[:, None]) * s
                )
                back = np.einsum("icd,id->ic", Ps[j], back)
        return total / len(p), grad / len(p)

    if start is None:
        start = np.zeros(len(names) + 1)
        # wide noise first: every transition possible
        start[0], start[-2], start[-1] = 0.0, 0.9, 0.0
    res = minimize(
        negLogLik, start, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000}
    )
    t = res.x
    nz, nk = Z.shape[1], 1 + len(knots)
    beta = np.empty(len(names))
    beta[:nz] = t[:nz] / sd
    beta[nz : nz + nk] = t[nz : nz + nk] / 20
    beta[-1] = t[-2]
    beta[0] = t[0] - np.sum(t[1:nz] * mu[1:] / sd[1:]) - 50 / 20 * np.sum(t[nz : nz + nk])
    if sumToOne:
        beta[names.index(meanName(v))] = 1 - beta[-1]
    elif beta[-1] + beta[names.index(meanName(v))] > 1:
        # own count + own mean weights above 1 in total let the yearly chain run away:
        # tie them to 1
        return fitCountChain(p, v, knots, top, verbose, sumToOne=True, start=t)
    out = {
        "rf": v,
        "beta": dict(zip(names, beta)),
        "sigma": float(np.exp(t[-1])),
        "studyNames": studyNames,
        "studyShare": {s_: float((p.study == s_[6:]).mean()) for s_ in studyNames},
        "knots": list(knots),
        "nPairs": len(p),
        "nPersons": int(p.id.nunique()),
        "negLogLik": res.fun,
        "converged": bool(res.success),
    }
    if verbose:
        print(
            f"{v:>22}: own count {beta[-1]:.3f} noise SD {out['sigma']:.3f} "
            f"negLogLik {res.fun:.4f} "
            f"converged {res.success} pairs {len(p):,}"
        )
    return out


def countToSpec(fit, v):
    """The count fit in the spec's form, at the average study; the residual SD is the noise of the
    rounded draw."""
    b = fit["beta"]
    co = {k: float(x) for k, x in b.items() if not k.startswith("study_")}
    co["Intercept"] += sum(fit["studyShare"][s] * b[s] for s in fit["studyNames"])
    return {
        "coefficients": co,
        "coefficient_standard_errors": {k: float("nan") for k in co},
        "residual_mean": 0.0,
        "residual_standard_deviation": fit["sigma"],
    }


# [current models 1/3] settings and helpers for the models microsim uses
A1C_SHIFT = 4.0  # A1c is modelled as log(A1c - 4): its noise grows with the distance above 4
# triglycerides, LDL: only pairs at least this far apart, so short-term wobble is not counted as
# yearly change
MIN_GAP_YEARS = 5
# statin, BP medication: only pairs starting in this year or later (prescribing changed)
FIRST_YEAR = 2000
# calendar year of each study's first visit
BASEYEAR = {
    "aric": 1988,
    "cardia": 1985.5,
    "chs": 1989.5,
    "fos": 1973,
    "mesa": 2001,
    "nomas": 1997,
}
# age categories; the category left out is the reference
# reference 55-64
BANDS_BP = {
    "ageUnder35": (0, 35),
    "age35to44": (35, 45),
    "age45to54": (45, 55),
    "age65to74": (65, 75),
    "age75plus": (75, 200),
}
# reference 55-64
BANDS_A1C = {
    "ageUnder45": (0, 45),
    "age45to54": (45, 55),
    "age65to74": (65, 75),
    "age75plus": (75, 200),
}
# reference 50-59
BANDS_TEN = {
    "ageUnder40": (0, 40),
    "age40to49": (40, 50),
    "age60to69": (60, 70),
    "age70to79": (70, 80),
    "age80plus": (80, 200),
}
AGE_BANDS = None  # when set, the on/off fit uses these age categories instead of a straight line
WITH_BP_TERMS = False  # when True, the last SBP and DBP (log) enter the on/off and count fits


def addStartColumnsCurrent(d):
    """Per visit row: the value and the history mean (this visit included) of every modelled
    risk factor, named as the model at the NEXT step sees them (lagX, meanLagX). The log floor
    is the smallest positive value (creatinine is below 1)."""
    d = d.sort_values(["id", "age"]).reset_index(drop=True)
    for v in MODELS:
        x = (
            np.log(d[v].clip(lower=d.loc[d[v] > 0, v].min()))
            if v in LOGGED
            else d[v].astype(float)
        )
        d[lagName(v)] = x
        d[meanName(v)] = x.groupby(d["id"]).expanding().mean().reset_index(level=0, drop=True)
    d["study"] = d.studyname.str.strip("b'")
    # approximate calendar year of the visit
    d["cal"] = d.study.map(BASEYEAR) + d.age - d.groupby("id").age.transform("first")
    # measured A1c ever 6.5+, up to this visit
    d["everDm"] = d.a1c.where(d.obsA1c).groupby(d.id).cummax().ge(6.5).astype(float)
    count = d.antiHypertensiveCount.astype(float).round()
    # share of past visits treated
    d["meanLagAnyAntiHypertensive"] = (
        (count >= 1).astype(float).groupby(d.id).expanding().mean().reset_index(level=0, drop=True)
    )
    # past mean of drugs beyond the first
    d["meanLagAntiHypertensiveExtra"] = (
        (count - 1).clip(lower=0).groupby(d.id).expanding().mean().reset_index(level=0, drop=True)
    )
    return d


def ageTerms(age, knots):
    """The age columns of a fit: a straight line with knots, or one column per category when
    AGE_BANDS is set."""
    if AGE_BANDS is None:
        return _lineAgeTerms(age, knots)
    # 50 + 20 * indicator: the fits above work with (ageTerms - 50) / 20, which is then
    # exactly the 0/1 indicator
    return np.column_stack(
        [50 + 20.0 * ((age >= lo) & (age < hi)) for lo, hi in AGE_BANDS.values()]
    )


def staticDesign(p, v):
    """The terms that stay fixed over the gap, with the last SBP and DBP (log) added when
    WITH_BP_TERMS is on. Returns matrix, names, and the study dummy names."""
    Z, zNames, studyNames = _baseStaticDesign(p, v)
    # values at the start visit, held over the gap; placed before the study columns
    if WITH_BP_TERMS:
        k = len(zNames) - len(studyNames)
        Z = np.column_stack(
            [Z[:, :k], p["logLagSbp"].to_numpy(float), p["logLagDbp"].to_numpy(float), Z[:, k:]]
        )
        zNames = zNames[:k] + ["logLagSbp", "logLagDbp"] + zNames[k:]
    return Z, zNames, studyNames


def asSpec(co, sd):
    """Coefficients and a noise SD in the layout of a spec file."""
    return {
        "coefficients": co,
        "coefficient_standard_errors": {k: float("nan") for k in co},
        "residual_mean": 0.0,
        "residual_standard_deviation": float(sd),
    }


def fitARCategories(p, y0, y1, lastName, extra, bands={}, byGender=False):
    """Yearly step y_k = rho*y_(k-1) + (1-rho)*target + noise through gaps of n steps (unweighted),
    with age in categories (bands), or no age term. y0, y1: the values at the two visits;
    lastName: name of the own last value coefficient; extra: further fixed terms of the target,
    e.g. the own history mean or the diabetes flag; byGender: the categories also enter
    multiplied by gender. Returns the spec, at the average study."""
    n, a0, step, sex = (
        p.n.to_numpy(),
        p.age.to_numpy(float),
        (p.gap / p.n).to_numpy(float),
        p.gender.to_numpy(float),
    )
    cols = {"Intercept": np.ones(len(p))}
    for lev in ["1", "2"]:
        cols[f"smokingStatus[T.{lev}]"] = (p.smokingStatus.astype(str) == lev).to_numpy(float)
    for lev in ["3", "4", "5"]:
        cols[f"raceEthnicity[T.{lev}]"] = (p.raceEthnicity.astype(str) == lev).to_numpy(float)
    cols["gender"] = sex
    cols.update(extra)
    # first study = reference; averaged out below
    studies = ["study_" + s for s in sorted(p.study.unique())[1:]]
    for s in studies:
        cols[s] = (p.study == s[6:]).to_numpy(float)
    Z, names = np.column_stack(list(cols.values())), list(cols)
    ageNamesHere = list(bands) + ([k + "#gender" for k in bands] if byGender else [])

    def solve(rho):
        """Least squares for a given rho. Returns (coefficients, residuals)."""
        # the age categories as the yearly chain accumulates them
        path = np.zeros((len(p), len(bands)))
        for k in range(1, n.max() + 1):
            live = n >= k
            age = a0[live] + k * step[live]
            for j, (lo, hi) in enumerate(bands.values()):
                path[live, j] += rho ** (n[live] - k) * ((age >= lo) & (age < hi))
        X = np.column_stack(
            [(1 - rho**n)[:, None] * Z, (1 - rho) * path]
            + ([(1 - rho) * path * sex[:, None]] if byGender else [])
        )
        r = y1 - rho**n * y0
        b = np.linalg.lstsq(X, r, rcond=None)[0]
        return b, r - X @ b

    rho = minimize_scalar(
        lambda r: np.sum(solve(r)[1] ** 2), bounds=(0.001, 0.999), method="bounded"
    ).x
    b, e = solve(rho)
    # residual variance by gap
    A, B = nnls(np.column_stack([1 - rho ** (2 * n), np.ones(len(n))]), e**2)[0]
    co = dict(zip(names + ageNamesHere, (1 - rho) * b))
    co["Intercept"] += sum((p.study == s[6:]).mean() * co[s] for s in studies)  # average study
    co = {k: float(x) for k, x in co.items() if not k.startswith("study_")}
    co[lastName] = float(rho)
    return asSpec(co, np.sqrt(A * (1 - rho**2) + B))  # noise SD of a one-year step


def fitProbitCategories(p, v, bands):
    """The on/off yearly chain of fitProbitChain with age in categories (bands). Returns the spec,
    at the average study."""
    global AGE_BANDS
    AGE_BANDS = bands
    # the knot list only sets the number of age columns
    fit = fitProbitChain(p, v, list(range(1, len(bands))), verbose=False)
    AGE_BANDS = None
    b = fit["beta"]
    # the age columns, in the order of bands
    raw = [b["age"]] + [b[f"after{k}Age"] for k in range(1, len(bands))]
    co = {
        k: float(x)
        for k, x in b.items()
        if not k.startswith("study_") and k != "age" and not k.startswith("after")
    }
    # +0.5: microsim turns on when predictor + noise > 0.5
    co["Intercept"] += (
        50 * sum(raw) + 0.5 + sum(fit["studyShare"][s] * b[s] for s in fit["studyNames"])
    )
    co.update({k: float(20 * x) for k, x in zip(bands, raw)})
    return asSpec(co, 1.0)


# alcohol (added 2026-12-07): two models, as for BP medication
# so that the start columns and the pairs are built for alcohol too
MODELS["alcoholDrinksPerWeek"] = {}
# AFib: the chance of developing it; permanent once it occurs
MODELS["afib"] = {}
# coefficient of the own last value that keeps an on/off model on: microsim turns on when
# predictor + N(0, 1) > 0.5, which with 10 added is certain
STAYS_ON = 10.0
# drinks per week from which a person counts as a regular drinker; the cohorts record few values
# under 1
REGULAR_DRINKER = 1.0


def fitARStraightAge(p, y0, y1, lastName, extra):
    """As fitARCategories (unweighted yearly step through gaps of n steps) with age as a straight
    line. Returns the spec, at the average study."""
    n, a0, step = p.n.to_numpy(), p.age.to_numpy(float), (p.gap / p.n).to_numpy(float)
    cols = {"Intercept": np.ones(len(p))}
    for lev in ["1", "2"]:
        cols[f"smokingStatus[T.{lev}]"] = (p.smokingStatus.astype(str) == lev).to_numpy(float)
    for lev in ["3", "4", "5"]:
        cols[f"raceEthnicity[T.{lev}]"] = (p.raceEthnicity.astype(str) == lev).to_numpy(float)
    cols["gender"] = p.gender.to_numpy(float)
    cols.update(extra)
    # first study = reference; averaged out below
    studies = ["study_" + s for s in sorted(p.study.unique())[1:]]
    for s in studies:
        cols[s] = (p.study == s[6:]).to_numpy(float)
    Z, names = np.column_stack(list(cols.values())), list(cols)

    def solve(rho):
        """Least squares for a given rho. Returns (coefficients, residuals)."""
        path = np.zeros(len(p))  # age as the yearly chain accumulates it
        for k in range(1, n.max() + 1):
            live = n >= k
            path[live] += rho ** (n[live] - k) * (a0[live] + k * step[live])
        X = np.column_stack([(1 - rho**n)[:, None] * Z, (1 - rho) * path])
        r = y1 - rho**n * y0
        b = np.linalg.lstsq(X, r, rcond=None)[0]
        return b, r - X @ b

    rho = minimize_scalar(
        lambda r: np.sum(solve(r)[1] ** 2), bounds=(0.001, 0.999), method="bounded"
    ).x
    b, e = solve(rho)
    # residual variance by gap
    A, B = nnls(np.column_stack([1 - rho ** (2 * n), np.ones(len(n))]), e**2)[0]
    co = dict(zip(names + ["age"], (1 - rho) * b))
    co["Intercept"] += sum((p.study == s[6:]).mean() * co[s] for s in studies)  # average study
    co = {k: float(x) for k, x in co.items() if not k.startswith("study_")}
    co[lastName] = float(rho)
    return asSpec(co, np.sqrt(A * (1 - rho**2) + B))  # noise SD of a one-year step
