"""
Benchmark data for Indian mutual fund performance comparison.

IMPORTANT ACCURACY NOTE
----------------------
The previous version pulled benchmark *indices* from Yahoo Finance (yfinance).
That is unreliable from servers (Yahoo rate-limits aggressively) and many Indian
index tickers simply do not exist on Yahoo. To make comparisons reproducible and
fully AMFI-sourced, benchmarks here are **Total-Return proxies built from the NAV
of low-cost index funds that track each index** (fetched from the same mfapi.in
feed as the fund NAVs). An index fund's NAV already embeds dividends/reinvestment
(i.e. it is a TRI proxy) and carries only a small, well-understood tracking-error
and expense-ratio drag.

Each benchmark alias maps to one or more *direct-growth index fund* scheme codes.
Where several exist they are averaged to reduce single-fund tracking-error noise.
"""

from __future__ import annotations

from typing import Optional, Dict, List
import pandas as pd

from . import fetch as _fetch
from . import clean as _clean

# alias -> list of direct-growth index-fund scheme codes (primary first)
INDEX_FUNDS: Dict[str, List[int]] = {
    "nifty50": [119063, 120716, 118347],            # HDFC / UTI / IDBI Nifty 50 Index
    "sensex": [141841],                              # ICICI Pru BSE Sensex Index
    "nifty100": [147666],                            # Axis Nifty 100 Index
    "nifty500": [147625],                            # Motilal Oswal Nifty 500 Index
    "nifty_next50": [149288, 148945, 118348],        # HDFC / SBI / IDBI Nifty Next 50
    "nifty_midcap150": [147622],                     # Motilal Oswal Nifty Midcap 150
    "nifty_smallcap250": [147623],                   # Motilal Oswal Nifty Smallcap 250
    "nifty_largemidcap250": [149343],                # Edelweiss NIFTY LargeMidcap 250
    "nifty_bank": [147620],                          # Motilal Oswal Nifty Bank
    "nifty_pharma": [150930],                        # ICICI Pru Nifty Pharma
}

# category mapping for each alias
_CATEGORY = {
    "nifty50": "broad_market",
    "sensex": "broad_market",
    "nifty100": "large_cap",
    "nifty500": "broad_market",
    "nifty_next50": "large_mid_cap",
    "nifty_midcap150": "mid_cap",
    "nifty_smallcap250": "small_cap",
    "nifty_largemidcap250": "large_mid_cap",
    "nifty_bank": "sectoral",
    "nifty_pharma": "sectoral",
}


def _cat(alias: str) -> str:
    return _CATEGORY.get(alias, "other")


# Human-readable metadata (kept for list_benchmarks / backwards compatibility)
BENCHMARKS: Dict[str, dict] = {
    alias: {
        "name": alias.replace("_", " ").title(),
        "scheme_codes": codes,
        "category": _cat(alias),
        "source": "AMFI index-fund NAV (TRI proxy)",
    }
    for alias, codes in INDEX_FUNDS.items()
}


_ALIAS_MAP: Dict[str, str] = {
    "nifty": "nifty50", "nifty 50": "nifty50", "bse": "sensex",
    "sensex": "sensex", "midcap": "nifty_midcap150", "midcap150": "nifty_midcap150",
    "smallcap": "nifty_smallcap250", "smallcap250": "nifty_smallcap250",
    "largecap": "nifty100", "nifty100": "nifty100", "nifty500": "nifty500",
    "next50": "nifty_next50", "bank": "nifty_bank", "pharma": "nifty_pharma",
}


def list_benchmarks(category: Optional[str] = None) -> pd.DataFrame:
    """Return a DataFrame of all available benchmark proxies."""
    rows = []
    for alias, meta in BENCHMARKS.items():
        rows.append({
            "alias": alias,
            "name": meta["name"],
            "scheme_codes": ",".join(str(c) for c in meta["scheme_codes"]),
            "category": meta["category"],
            "source": meta["source"],
        })
    df = pd.DataFrame(rows)
    if category:
        df = df[df["category"] == category]
    return df.reset_index(drop=True)


def resolve_benchmark(identifier: str) -> str:
    """Resolve an alias/shorthand/partial-name to a key in INDEX_FUNDS.

    Raises ValueError if nothing matches.
    """
    key = identifier.strip().lower()
    if key in INDEX_FUNDS:
        return key
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    if key in BENCHMARKS:
        return key
    # partial match against alias or human-readable name
    for alias, meta in BENCHMARKS.items():
        name = meta["name"].lower()
        if key in alias or key in name:
            return alias
    available = ", ".join(sorted(INDEX_FUNDS.keys()))
    raise ValueError(
        f"Unknown benchmark '{identifier}'. Available aliases:\n  {available}"
    )


def _fetch_index_nav(code: int, start: Optional[str], end: Optional[str]) -> pd.Series:
    payload = _fetch.fetch_scheme(str(code))
    df = _clean.raw_to_dataframe(payload.get("data", []))
    df = _clean.clean_nav(df)
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.set_index("date")["nav"].rename(str(code))


def get_benchmark(
    identifier: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    force_refresh: bool = False,
) -> pd.Series:
    """
    Fetch a benchmark series as a date-indexed pd.Series (decimal NAV levels).

    The benchmark is the (averaged) NAV of the index fund(s) tracking the index,
    which is a Total-Return proxy. `identifier` may be an alias
    (e.g. 'nifty50', 'nifty_midcap150') or a raw AMFI scheme code.
    """
    # Allow a raw scheme code to be used directly as a TRI proxy.
    if str(identifier).strip().isdigit():
        return _fetch_index_nav(int(identifier), start, end)

    alias = resolve_benchmark(identifier)
    codes = INDEX_FUNDS[alias]
    series_list = [_fetch_index_nav(c, start, end) for c in codes]
    # Align on common dates and average to suppress single-fund noise.
    aligned = pd.concat(series_list, axis=1).dropna()
    out = aligned.mean(axis=1)
    out.name = BENCHMARKS[alias]["name"]
    return out


# ── Category-aware benchmark selection ────────────────────────────────────────

def benchmark_for_category(category: str) -> str:
    """
    Pick the most appropriate benchmark alias for an AMFI scheme_category string
    (e.g. 'Equity Scheme - Large Cap Fund' -> 'nifty100').
    """
    c = (category or "").lower()
    if "large & mid" in c or "largemid" in c:
        return "nifty_largemidcap250"
    if "mid cap" in c:
        return "nifty_midcap150"
    if "small cap" in c:
        return "nifty_smallcap250"
    if "large cap" in c:
        return "nifty100"
    if "flexi" in c or "multi cap" in c or "elss" in c:
        return "nifty500"
    if "value" in c or "contra" in c:
        return "nifty500"
    if "sector" in c or "thematic" in c:
        return "nifty500"
    if "debt" in c:
        return "nifty50"  # debt is compared on a relative basis; caller may override
    return "nifty50"
