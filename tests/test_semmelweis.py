import numpy as np
import pandas as pd
import pytest

from semmelweis import averted, break_scan, compare_tables, design, fit, placebo_steps, step_ratio


def simulated(step: float = np.log(0.25), start: str = "1847-06-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1841-01-01", "1849-03-01", freq="MS")
    X = design(dates, start)
    eta = -2.3 + 0.3 * X.cos + step * X.step
    births = rng.integers(220, 320, len(dates))
    deaths = rng.binomial(births, 1 / (1 + np.exp(-eta)))
    return pd.DataFrame({"date": dates, "births": births, "deaths": deaths})


def test_design_columns():
    X = design(pd.date_range("1847-01-01", periods=12, freq="MS"), "1847-06-01")
    assert X.step.tolist() == [0] * 5 + [1] * 7
    assert X.trend_after.iloc[5] == 0 and X.trend_after.iloc[-1] == pytest.approx(6 / 12)


def test_fit_recovers_the_step():
    """Across 20 simulated series the 95% interval should cover the true ratio about 19 times."""
    results = [step_ratio(fit(simulated(seed=s))) for s in range(20)]
    covered = sum(lo < 0.25 < hi for _, lo, hi in results)
    assert covered >= 16
    assert 0.18 < np.median([rr for rr, _, _ in results]) < 0.33


def test_break_scan_finds_the_true_break():
    scan = break_scan(simulated(), "1845-01-01", "1848-06-01")      # level-only breaks
    assert abs((scan.loc[scan.deviance.idxmin(), "break"] - pd.Timestamp("1847-06-01")).days) <= 62


def test_placebo_steps_are_small_without_a_change():
    p = placebo_steps(simulated(step=0.0))
    assert len(p) > 30 and p.step.abs().max() < 1.0


def test_averted_counts_the_gap():
    m = simulated()
    a = averted(fit(m), m)
    assert a["months"] == 22 and a["low"] < a["averted"] < a["high"] and a["averted"] > 0


def test_compare_tables():
    monthly = pd.DataFrame({"date": pd.to_datetime(["1841-01-01", "1841-02-01"]), "births": [100, 100], "deaths": [5, 5]})
    yearly = pd.DataFrame({"year": [1841], "births": [250], "deaths": [10], "clinic": ["clinic 1"]})
    t = compare_tables(monthly, yearly)
    assert t.loc[1841, "births_gap_%"] == pytest.approx(-20)


def test_interval_coverage_in_simulation():
    """The quasi-binomial interval should cover the true step about 95% of the time."""
    covered = sum(lo < 0.25 < hi for _, lo, hi in (step_ratio(fit(simulated(seed=s))) for s in range(100)))
    assert covered >= 88


def test_autocorrelation_widening_never_narrows():
    from semmelweis import lag1_autocorrelation
    r = fit(simulated())
    _, lo, hi = step_ratio(r)
    _, lo2, hi2 = step_ratio(r, inflate_for_autocorrelation=True)
    assert lo2 <= lo and hi2 >= hi and -1 < lag1_autocorrelation(r) < 1


def test_level_only_design_and_averted_widening():
    X = design(pd.date_range("1847-01-01", periods=12, freq="MS"), "1847-06-01", trend_change=False)
    assert "trend_after" not in X
    m = simulated()
    r = fit(m, trend_change=False)
    a, b = averted(r, m), averted(r, m, inflate_for_autocorrelation=True)
    assert b["low"] <= a["low"] and b["high"] >= a["high"]


def test_trend_uses_calendar_time_across_a_missing_month():
    dates = pd.Series(pd.to_datetime(["1841-10-01", "1841-11-01", "1842-01-01"]))
    assert design(dates, "1847-06-01").trend.tolist() == pytest.approx([0, 1 / 12, 3 / 12])
