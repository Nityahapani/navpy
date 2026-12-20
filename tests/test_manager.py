"""
Tests for the manager-screener stack: risk-free series, manager directory,
benchmark category mapping, and the attribution engine (network mocked).
"""

import numpy as np
import pandas as pd
import pytest

from navpy import rf
from navpy import managers
from navpy import benchmarks
from navpy import manager_engine


# ── risk-free series ──────────────────────────────────────────────────────────

def test_rf_on_returns_decimal():
    rate = rf.rf_on("2026-09-23")
    assert 0.05 < rate < 0.06  # latest cut-off ~5.39%
    assert isinstance(rate, float)


def test_rf_on_earlier_date_lower():
    # 2013 T-bill yields were materially higher than 2026
    old = rf.rf_on("2013-05-28")
    new = rf.rf_on("2026-09-23")
    assert old > new


def test_rf_series_indexed():
    s = rf.rf_series(start="2020-01-01", end="2020-12-31")
    assert isinstance(s, pd.Series)
    assert s.index.is_monotonic_increasing
    assert (s > 0).all()


def test_rf_source_citation():
    assert "RBI" in rf.source() or "Reserve Bank" in rf.source()


# ── manager directory ────────────────────────────────────────────────────────

def test_list_managers_nonempty():
    names = managers.list_managers()
    assert "Rajeev Thakkar" in names
    assert "Taher Badshah" in names


def test_search_managers_substring():
    hits = managers.search_managers("thakkar")
    assert "Rajeev Thakkar" in hits


def test_manager_alias_search_and_resolution():
    assert "Sankaran Naren" in managers.search_managers("S. Naren")
    resolved = managers.get_manager("S. Naren")
    assert resolved.name == "Sankaran Naren"


def test_tenure_provenance_fields_are_loaded():
    manager = managers.get_manager("Amit Ganatra")
    tenure = manager.tenures[0]
    assert tenure.attribution_scope == "shared"
    assert tenure.source_url.startswith("https://")
    assert tenure.start_precision == "day"


def test_get_manager_tenures():
    m = managers.get_manager("Rajeev Thakkar")
    assert len(m.tenures) >= 1
    t = m.tenures[0]
    assert t.scheme_code == 122639  # PPFAS Flexi Cap (Direct-Growth)
    assert t.is_current


def test_get_manager_unknown_raises():
    with pytest.raises(KeyError):
        managers.get_manager("Nobody McNonexistent")


def test_tenure_years_positive():
    m = managers.get_manager("Taher Badshah")
    for t in m.tenures:
        assert t.years() > 0


# ── benchmarks ────────────────────────────────────────────────────────────────

def test_benchmark_for_category_large_cap():
    assert benchmarks.benchmark_for_category(
        "Equity Scheme - Large Cap Fund"
    ) == "nifty100"


def test_benchmark_for_category_small_cap():
    assert benchmarks.benchmark_for_category(
        "Equity Scheme - Small Cap Fund"
    ) == "nifty_smallcap250"


def test_resolve_benchmark_alias_and_partial():
    assert benchmarks.resolve_benchmark("nifty50") == "nifty50"
    assert benchmarks.resolve_benchmark("nifty") == "nifty50"
    assert benchmarks.resolve_benchmark("Nifty Bank") == "nifty_bank"


def test_resolve_benchmark_unknown_raises():
    with pytest.raises(ValueError):
        benchmarks.resolve_benchmark("not_a_benchmark_xyz")


def test_list_benchmarks_schema():
    df = benchmarks.list_benchmarks()
    assert "alias" in df.columns
    assert "scheme_codes" in df.columns
    assert "category" in df.columns
    assert "mid_cap" in set(df["category"])


# ── attribution engine (network mocked) ───────────────────────────────────────

def _fake_nav(start="2018-01-01", n=800, drift=0.0006, vol=0.009, seed=1):
    np.random.seed(seed)
    dates = pd.date_range(start, periods=n, freq="B")
    vals = 100 * np.cumprod(1 + np.random.normal(drift, vol, n))
    return pd.Series(vals, index=dates, name="nav")


def test_analyse_tenure_metrics(monkeypatch):
    nav = _fake_nav()
    bench = _fake_nav(drift=0.0003, vol=0.007, seed=2)

    mgr_t = managers.get_manager("Rajeev Thakkar").tenures[0]
    # restrict tenure window to the synthetic data range
    mgr_t.start = nav.index[0]
    mgr_t.end = nav.index[-1]

    monkeypatch.setattr(
        manager_engine, "_nav_for_scheme", lambda code, start, end: nav
    )
    monkeypatch.setattr(
        manager_engine._benchmarks, "get_benchmark",
        lambda alias, start=None, end=None: bench
    )

    tm = manager_engine.analyse_tenure(mgr_t)
    assert 0 < tm.cagr  # synthetic drift is positive
    assert tm.vol > 0
    assert tm.max_dd < 0
    assert -1 < tm.beta < 2
    assert tm.nav_start == nav.index[0].date().isoformat()
    assert tm.nav_end == nav.index[-1].date().isoformat()
    assert tm.nav_observations == len(nav)
    assert tm.years == round((nav.index[-1] - nav.index[0]).days / 365.25, 2)
    assert tm.tenure_years == round(mgr_t.years(), 2)


def test_analyse_tenure_uses_actual_nav_coverage(monkeypatch):
    nav = _fake_nav(start="2018-01-01", n=800)
    bench = _fake_nav(start="2018-01-01", n=800, drift=0.0003, vol=0.007, seed=2)
    tenure = managers.get_manager("Rajeev Thakkar").tenures[0]
    tenure.start = pd.Timestamp("2015-01-01")
    tenure.end = nav.index[-1]
    monkeypatch.setattr(manager_engine, "_nav_for_scheme", lambda code, start, end: nav)
    monkeypatch.setattr(
        manager_engine._benchmarks, "get_benchmark",
        lambda alias, start=None, end=None: bench
    )

    metrics = manager_engine.analyse_tenure(tenure)
    observed_years = round((nav.index[-1] - nav.index[0]).days / 365.25, 2)
    assigned_years = round((tenure.end - tenure.start).days / 365.25, 2)
    assert metrics.years == observed_years
    assert metrics.tenure_years == assigned_years
    assert metrics.years < metrics.tenure_years
    assert metrics.nav_start == "2018-01-01"


def test_manager_scorecard_aggregate(monkeypatch):
    nav = _fake_nav()
    bench = _fake_nav(drift=0.0003, vol=0.007, seed=2)

    monkeypatch.setattr(
        manager_engine, "_nav_for_scheme", lambda code, start, end: nav
    )
    monkeypatch.setattr(
        manager_engine._benchmarks, "get_benchmark",
        lambda alias, start=None, end=None: bench
    )

    sc = manager_engine.manager_scorecard("Rajeev Thakkar")
    agg = sc.aggregate()
    assert agg["manager"] == "Rajeev Thakkar"
    assert agg["n_tenures"] >= 1
    assert "weighted_cagr_pct" in agg


def test_screen_runs(monkeypatch):
    nav = _fake_nav()
    bench = _fake_nav(drift=0.0003, vol=0.007, seed=2)

    monkeypatch.setattr(
        manager_engine, "_nav_for_scheme", lambda code, start, end: nav
    )
    monkeypatch.setattr(
        manager_engine._benchmarks, "get_benchmark",
        lambda alias, start=None, end=None: bench
    )

    df = manager_engine.screen(min_tenure_years=1.0)
    assert len(df) > 0
    assert "weighted_cagr_pct" in df.columns
    # sorted descending by the sort key
    vals = df["weighted_cagr_pct"].dropna().tolist()
    assert vals == sorted(vals, reverse=True)
