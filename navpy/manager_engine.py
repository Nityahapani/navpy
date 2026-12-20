"""
Manager attribution engine.

Given a manager's tenures (from navpy.managers), this reconstructs each scheme's
NAV history *during the manager's tenure* and attributes performance to the manager:

  * Absolute skill: CAGR, volatility, max drawdown, Calmar.
  * Relative skill: alpha & beta vs the scheme's category benchmark (a TRI proxy
    built from an index fund's NAV), information ratio, up/down capture,
    and a hit-rate (fraction of days the fund beat its benchmark).
  * Consistency: how often the manager delivered positive alpha across tenures.

The attribution math is fully derived from AMFI NAV data; only the
manager->scheme->tenure mapping (navpy/data/managers.csv) is a curated input,
and every tenure carries its own confidence + source.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd

from . import fetch as _fetch
from . import clean as _clean
from . import managers as _managers
from . import benchmarks as _benchmarks
from . import rf as _rf
from .managers import Manager, Tenure

TRADING_DAYS = 252


# ── low-level analytics (numpy/pandas only, no scipy) ──────────────────────────

def _nav_for_scheme(code: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    payload = _fetch.fetch_scheme(str(code))
    df = _clean.raw_to_dataframe(payload.get("data", []))
    df = _clean.clean_nav(df)
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    return df.set_index("date")["nav"].rename(str(code))


def _cagr(nav: pd.Series) -> float:
    if len(nav) < 2:
        return float("nan")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1


def _volatility(nav: pd.Series) -> float:
    if len(nav) < 2:
        return float("nan")
    r = nav.pct_change().dropna()
    return r.std() * np.sqrt(TRADING_DAYS)


def _max_drawdown(nav: pd.Series) -> float:
    if nav.empty:
        return float("nan")
    roll_max = nav.cummax()
    return float(((nav - roll_max) / roll_max).min())


def _aligned_returns(fund: pd.Series, bm: pd.Series):
    f = fund.pct_change().dropna()
    b = bm.pct_change().dropna()
    joined = pd.concat([f, b], axis=1, join="inner").dropna()
    return joined.iloc[:, 0], joined.iloc[:, 1]


def _alpha_beta(fund_ret: pd.Series, bm_ret: pd.Series, rf_daily: pd.Series):
    """Annualized regression alpha and beta using date-aligned daily T-bill yields."""
    rf_d = rf_daily.reindex(fund_ret.index).astype(float) / TRADING_DAYS
    ex_f = fund_ret - rf_d
    ex_b = bm_ret - rf_d
    if len(ex_f) < 30:
        return float("nan"), float("nan")
    beta, alpha = np.polyfit(ex_b.values, ex_f.values, 1)
    return float(alpha * TRADING_DAYS), float(beta)


def _information_ratio(fund_ret: pd.Series, bm_ret: pd.Series) -> float:
    active = fund_ret - bm_ret
    te = active.std() * np.sqrt(TRADING_DAYS)
    if te == 0 or len(active) < 10:
        return float("nan")
    return float((active.mean() * TRADING_DAYS) / te)


def _updown_capture(fund_ret: pd.Series, bm_ret: pd.Series):
    up = fund_ret[bm_ret > 0]
    dn = fund_ret[bm_ret < 0]
    uc = (up.mean() / bm_ret[bm_ret > 0].mean() * 100) if len(up) > 5 else float("nan")
    dc = (dn.mean() / bm_ret[bm_ret < 0].mean() * 100) if len(dn) > 5 else float("nan")
    return float(uc), float(dc)


def _hit_rate(fund_ret: pd.Series, bm_ret: pd.Series) -> float:
    joined = pd.concat([fund_ret, bm_ret], axis=1, join="inner").dropna()
    if len(joined) == 0:
        return float("nan")
    return float((joined.iloc[:, 0] > joined.iloc[:, 1]).mean() * 100)


# ── per-tenure analysis ────────────────────────────────────────────────────────

@dataclass
class TenureMetrics:
    scheme_code: int
    scheme_name: str
    category: str
    start: str
    end: str
    years: float  # observed fund-NAV performance window, not the manager's assigned dates
    tenure_years: float  # assigned manager-tenure window from the curated dataset
    nav_start: Optional[str]
    nav_end: Optional[str]
    nav_observations: int
    cagr: float
    vol: float
    max_dd: float
    calmar: float
    bench_alias: str
    bench_cagr: float
    alpha: float
    beta: float
    ir: float
    up_cap: float
    dn_cap: float
    hit_rate: float
    confidence: str


def analyse_tenure(t: Tenure) -> TenureMetrics:
    nav = _nav_for_scheme(t.scheme_code, t.start, t.end)
    cagr = _cagr(nav)
    vol = _volatility(nav)
    mdd = _max_drawdown(nav)
    calmar = (cagr / abs(mdd)) if mdd != 0 and not np.isnan(mdd) else float("nan")
    observed_years = (
        (nav.index[-1] - nav.index[0]).days / 365.25
        if len(nav) >= 2 else 0.0
    )
    nav_start = nav.index[0].date().isoformat() if not nav.empty else None
    nav_end = nav.index[-1].date().isoformat() if not nav.empty else None

    bench_alias = _benchmarks.benchmark_for_category(t.category)
    bench_cagr = float("nan")
    alpha = beta = ir = up_cap = dn_cap = hit_rate = float("nan")
    try:
        bench = _benchmarks.get_benchmark(
            bench_alias,
            start=str(t.start.date()),
            end=str(t.end.date()),
        )
        if not bench.empty and len(bench) >= 2:
            f_ret, b_ret = _aligned_returns(nav, bench)
            if len(f_ret) >= 30:
                # Match each fund/benchmark daily return to the latest RBI T-bill
                # auction yield known on that date (never a future observation).
                rf_observations = _rf.rf_series()
                rf_daily = rf_observations.reindex(
                    rf_observations.index.union(f_ret.index)
                ).sort_index().ffill().reindex(f_ret.index)
                if rf_daily.isna().any():
                    first_rate = _rf.rf_on(f_ret.index[0])
                    rf_daily = rf_daily.fillna(first_rate)
                alpha, beta = _alpha_beta(f_ret, b_ret, rf_daily)
                ir = _information_ratio(f_ret, b_ret)
                up_cap, dn_cap = _updown_capture(f_ret, b_ret)
                hit_rate = _hit_rate(f_ret, b_ret)
                bench_cagr = _cagr(bench)
    except Exception:
        # Benchmark unavailable (network/coverage) — fund metrics still reported.
        pass

    return TenureMetrics(
        scheme_code=t.scheme_code,
        scheme_name=t.scheme_name,
        category=t.category,
        start=str(t.start.date()),
        end=str(t.end.date()),
        years=round(observed_years, 2),
        tenure_years=round(t.years(), 2),
        nav_start=nav_start,
        nav_end=nav_end,
        nav_observations=int(len(nav)),
        cagr=round(cagr * 100, 2) if not np.isnan(cagr) else float("nan"),
        vol=round(vol * 100, 2) if not np.isnan(vol) else float("nan"),
        max_dd=round(mdd * 100, 2) if not np.isnan(mdd) else float("nan"),
        calmar=round(calmar, 3) if not np.isnan(calmar) else float("nan"),
        bench_alias=bench_alias,
        bench_cagr=round(bench_cagr * 100, 2) if not np.isnan(bench_cagr) else float("nan"),
        alpha=round(alpha * 100, 2) if not np.isnan(alpha) else float("nan"),
        beta=round(beta, 3) if not np.isnan(beta) else float("nan"),
        ir=round(ir, 3) if not np.isnan(ir) else float("nan"),
        up_cap=round(up_cap, 1) if not np.isnan(up_cap) else float("nan"),
        dn_cap=round(dn_cap, 1) if not np.isnan(dn_cap) else float("nan"),
        hit_rate=round(hit_rate, 1) if not np.isnan(hit_rate) else float("nan"),
        confidence=t.confidence,
    )


# ── aggregate scorecard ────────────────────────────────────────────────────────

@dataclass
class ManagerScorecard:
    manager: str
    tenures: List[TenureMetrics] = field(default_factory=list)

    def aggregate(self) -> Dict[str, Any]:
        ts = [t for t in self.tenures if not np.isnan(t.cagr)]
        if not ts:
            return {}
        w = np.array([t.years for t in ts], dtype=float)
        w = w / w.sum()
        agg_cagr = float(np.dot([t.cagr for t in ts], w))
        alphas = [t.alpha for t in ts if not np.isnan(t.alpha)]
        agg_alpha = float(np.mean(alphas)) if alphas else float("nan")
        pos_alpha = sum(1 for a in alphas if a > 0)
        hits = [t.hit_rate for t in ts if not np.isnan(t.hit_rate)]
        avg_hit = float(np.mean(hits)) if hits else float("nan")
        best = max(ts, key=lambda t: t.cagr)
        worst = min(ts, key=lambda t: t.cagr)
        return {
            "manager": self.manager,
            "n_tenures": len(self.tenures),
            "total_years": round(float(sum(t.years for t in ts)), 1),
            "weighted_cagr_pct": round(agg_cagr, 2),
            "avg_alpha_pct": round(agg_alpha, 2) if not np.isnan(agg_alpha) else float("nan"),
            "consistency_pct": round(100 * pos_alpha / len(alphas), 1) if alphas else float("nan"),
            "avg_hit_rate_pct": round(avg_hit, 1) if not np.isnan(avg_hit) else float("nan"),
            "best_tenure": f"{best.scheme_name} ({best.cagr}%)",
            "worst_tenure": f"{worst.scheme_name} ({worst.cagr}%)",
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "manager": self.manager,
            "aggregate": self.aggregate(),
            "tenures": [asdict(t) for t in self.tenures],
        }


def manager_scorecard(name: str) -> ManagerScorecard:
    """Build a full scorecard for a manager (all tenures attributed from NAV)."""
    mgr: Manager = _managers.get_manager(name)
    tenures = [analyse_tenure(t) for t in mgr.tenures]
    return ManagerScorecard(manager=mgr.name, tenures=tenures)


# ── screener ───────────────────────────────────────────────────────────────────

def screen(
    min_tenure_years: float = 0.0,
    min_confidence: str = "medium",
    category: Optional[str] = None,
    sort_by: str = "weighted_cagr_pct",
) -> pd.DataFrame:
    """
    Rank managers by aggregate attribution metrics.

    Parameters
    ----------
    min_tenure_years : minimum years of observed fund-NAV coverage for each tenure.
    min_confidence   : 'high' or 'medium' — drop tenures below this confidence.
    category         : optional category filter (substring match).
    sort_by          : aggregate column to sort by.
    """
    conf_rank = {"medium": 0, "high": 1}
    min_c = conf_rank.get(min_confidence, 0)
    rows = []
    for name in _managers.list_managers():
        try:
            sc = manager_scorecard(name)
        except Exception:
            continue
        # filter tenures
        kept = []
        for t in sc.tenures:
            if t.years < min_tenure_years:
                continue
            if conf_rank.get(t.confidence, 0) < min_c:
                continue
            if category and category.lower() not in (t.category or "").lower():
                continue
            kept.append(t)
        if not kept:
            continue
        sc.tenures = kept
        agg = sc.aggregate()
        if agg:
            rows.append(agg)
    df = pd.DataFrame(rows)
    if not df.empty and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    return df
