"""Interrupted time-series analysis of Vienna General Hospital maternal deaths, 1841-1849.

Monthly deaths in Clinic 1 are modelled as binomial out of births, with a pre-existing trend,
a seasonal cycle, a change in level and in trend when handwashing began, and extra-binomial
variation (quasi-binomial scale).
The notebook uses these functions; tests/test_semmelweis.py checks them on simulated data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

HANDWASHING = "1847-06-01"   # chlorine handwashing began in mid-May 1847: June is the first full month


def load_monthly(path: str) -> pd.DataFrame:
    m = pd.read_csv(path, parse_dates=["date"])
    return m.assign(rate=m.deaths / m.births)


def load_yearly(path: str) -> pd.DataFrame:
    y = pd.read_csv(path)
    return y.assign(rate=y.deaths / y.births)


def design(dates: pd.Series, start: str | pd.Timestamp, trend_change: bool = True) -> pd.DataFrame:
    """Columns: level, trend (per year), step at `start`, change in trend after `start`
    (per year, only with `trend_change`), and one seasonal harmonic."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    months = dates.dt.year * 12 + dates.dt.month
    t = ((months - months.iloc[0]) / 12).to_numpy(dtype=float)   # calendar time: December 1841 is missing
    post = (dates >= pd.Timestamp(start)).to_numpy(dtype=float)
    first = np.argmax(post) if post.any() else len(post)
    month = dates.dt.month.to_numpy()
    X = pd.DataFrame({"const": 1.0, "trend": t, "step": post,
                      "trend_after": np.where(post > 0, t - t[min(first, len(t) - 1)], 0.0),
                      "sin": np.sin(2 * np.pi * month / 12), "cos": np.cos(2 * np.pi * month / 12)})
    return X if trend_change else X.drop(columns="trend_after")


def fit(m: pd.DataFrame, start: str | pd.Timestamp = HANDWASHING, trend_change: bool = True):
    """Quasi-binomial GLM (logit link): binomial deaths out of births, with the Pearson
    dispersion estimated by hand. (statsmodels' scale="X2" is wrong for a two-column count
    response, giving standard errors about 18 times too small in simulation; its Newey-West
    option, and a hand-coded one, cover the true step only about 73% of the time here because
    only 22 months follow the change.)"""
    X = design(m.date, start, trend_change)
    Y = np.column_stack([m.deaths, m.births - m.deaths])
    model = sm.GLM(Y, X, family=sm.families.Binomial())
    first = model.fit()
    return model.fit(scale=first.pearson_chi2 / first.df_resid)


def lag1_autocorrelation(result) -> float:
    r = np.asarray(result.resid_pearson)
    return float(np.corrcoef(r[1:], r[:-1])[0, 1])


def step_ratio(result, inflate_for_autocorrelation: bool = False) -> tuple[float, float, float]:
    """Odds ratio for the change in level with its 95% interval (at death rates of a few
    percent, close to the ratio of rates). With `inflate_for_autocorrelation`, the standard
    error is multiplied by sqrt((1 + r) / (1 - r)), r the lag-1 autocorrelation of the
    Pearson residuals: the usual AR(1) widening, a cautious upper bound for a level shift."""
    se = result.bse["step"]
    if inflate_for_autocorrelation:
        r = max(lag1_autocorrelation(result), 0.0)
        se *= np.sqrt((1 + r) / (1 - r))
    b = result.params["step"]
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))


def placebo_steps(m: pd.DataFrame, end: str = HANDWASHING, min_after: int = 12, min_before: int = 12) -> pd.DataFrame:
    """Fit the same model to the months before `end` only, with a fake start date at every
    month that leaves at least `min_before` months before and `min_after` months after it."""
    pre = m[m.date < pd.Timestamp(end)].reset_index(drop=True)
    rows = []
    for i in range(min_before, len(pre) - min_after + 1):
        r = fit(pre, pre.date[i])
        rows.append({"fake_start": pre.date[i], "step": r.params["step"]})
    return pd.DataFrame(rows)


def break_scan(m: pd.DataFrame, first: str, last: str, trend_change: bool = False) -> pd.DataFrame:
    """Deviance of the model with the break at each month from `first` to `last`. The
    best-fitting break has the lowest deviance (all fits have the same number of parameters).
    By default the break is a change in level only."""
    rows = []
    for d in pd.date_range(first, last, freq="MS"):
        r = fit(m, d, trend_change)
        rows.append({"break": d, "deviance": r.deviance, "step": r.params["step"]})
    return pd.DataFrame(rows)


def averted(result, m: pd.DataFrame, start: str = HANDWASHING, draws: int = 4000, seed: int = 0,
            inflate_for_autocorrelation: bool = False) -> dict:
    """Deaths expected after `start` had nothing changed (step and trend change removed),
    minus deaths observed, with a 95% interval from coefficient uncertainty (optionally
    widened for autocorrelation as in `step_ratio`)."""
    X = design(m.date, start, "trend_after" in result.params.index)
    after = (X.step > 0).to_numpy()
    counterfactual = X.loc[after].assign(step=0.0)
    if "trend_after" in counterfactual:
        counterfactual["trend_after"] = 0.0
    cov = result.cov_params()
    if inflate_for_autocorrelation:
        r = max(lag1_autocorrelation(result), 0.0)
        cov = cov * (1 + r) / (1 - r)
    rng = np.random.default_rng(seed)
    coefs = rng.multivariate_normal(result.params, cov, size=draws)
    p = 1 / (1 + np.exp(-(counterfactual.to_numpy() @ coefs.T)))
    expected = (p * m.births.to_numpy()[after, None]).sum(0)
    observed = float(m.deaths[after].sum())
    est = 1 / (1 + np.exp(-(counterfactual.to_numpy() @ result.params.to_numpy())))
    point = float((est * m.births.to_numpy()[after]).sum())
    return {"months": int(after.sum()), "observed": observed, "expected": point,
            "averted": point - observed, "low": float(np.percentile(expected, 2.5) - observed),
            "high": float(np.percentile(expected, 97.5) - observed)}


def compare_tables(monthly: pd.DataFrame, yearly: pd.DataFrame, clinic: str = "clinic 1") -> pd.DataFrame:
    """Births and deaths per year from the monthly table against the yearly table."""
    from_months = monthly.assign(year=monthly.date.dt.year).groupby("year")[["births", "deaths"]].sum()
    y = yearly[yearly.clinic == clinic].set_index("year")[["births", "deaths"]]
    out = from_months.join(y, lsuffix="_monthly", rsuffix="_yearly", how="inner")
    out["births_gap_%"] = 100 * (out.births_monthly / out.births_yearly - 1)
    return out
