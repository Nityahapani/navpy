"""
Risk-free rate series for India.

Uses the RBI 91-day Treasury Bill *cut-off yield* as the risk-free rate. The
series is the authoritative Reserve Bank of India data, republished by
Measure of India (CC BY 4.0) at:
    https://measure.thisindianlife.today/data/rates-tbill-91.csv

It is bundled in this package (navpy/data/rf_91dtbill.csv) so the library
never depends on a live endpoint at compute time. The series is weekly back to
1993; the value on or before any requested date is used (last-known-good).

All functions return the rate as a *decimal* (e.g. 0.0539 for 5.39%).
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path

_DATA_CANDIDATES = [
    Path(__file__).parent / "data" / "rf_91dtbill.csv",
    Path(__file__).parent.parent / "data" / "rf_91dtbill.csv",
    Path.cwd() / "data" / "rf_91dtbill.csv",
]

_SOURCE = "RBI 91-day Treasury Bill cut-off yield (via Measure of India, CC BY 4.0)"


def _resolve_path() -> Path:
    for p in _DATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "rf_91dtbill.csv not found. Tried: "
        + ", ".join(str(p) for p in _DATA_CANDIDATES)
    )


def _load() -> pd.DataFrame:
    df = pd.read_csv(_resolve_path())
    cols = {
        "date": "date",
        "91-day T-bill: cut-off yield": "cutoff",
        "91-day T-bill: weighted average yield": "wavg",
    }
    df = df.rename(columns=cols)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "cutoff"]).sort_values("date").reset_index(drop=True)
    return df


_series_cache: pd.DataFrame | None = None


def _get_series() -> pd.DataFrame:
    global _series_cache
    if _series_cache is None:
        _series_cache = _load()
    return _series_cache


def source() -> str:
    """Provenance of the bundled risk-free series."""
    return _SOURCE


def rf_on(date, use: str = "cutoff") -> float:
    """
    Annualised risk-free rate (decimal) applicable on or before `date`.

    Parameters
    ----------
    date : str or Timestamp
        Reference date. The most recent available yield on/before this date is used.
    use  : str
        'cutoff' (default, primary auction cut-off) or 'wavg' (weighted average).
    """
    s = _get_series()
    d = pd.Timestamp(date)
    past = s[s["date"] <= d]
    row = past.iloc[-1] if not past.empty else s.iloc[0]
    return float(row[use]) / 100.0


def rf_series(start=None, end=None, use: str = "cutoff") -> pd.Series:
    """Date-indexed Series of the risk-free rate (decimal) over [start, end]."""
    s = _get_series().copy()
    if start is not None:
        s = s[s["date"] >= pd.Timestamp(start)]
    if end is not None:
        s = s[s["date"] <= pd.Timestamp(end)]
    return (s.set_index("date")[use] / 100.0).rename("rf")
