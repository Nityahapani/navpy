"""
Fund-manager directory.

The core data problem for a *fund-manager* screener is that AMFI / mfapi.in does
NOT publish who managed which scheme and when. navpy solves this with a curated,
citable dataset (navpy/data/managers.csv) of manager -> scheme -> tenure.

Schema of managers.csv
----------------------
manager      : fund-manager name (as disclosed by the AMC)
scheme_code  : AMFI scheme code of the DIRECT-GROWTH plan used for attribution
scheme_name  : human-readable scheme name
category     : scheme category (used for benchmark selection)
start, end   : tenure window (ISO date; 'present' = still managing)
role         : e.g. 'Fund Manager', 'CIO / Fund Manager'
confidence   : 'high' (cross-checked against AMC disclosure) or 'medium'
source       : where the tenure was verified
source_url   : primary evidence link; corroborating_url is optional
*_precision  : 'day' or 'month', preserving date granularity in the source
attribution_scope : 'solo', 'shared', or 'unknown'; shared rows warn users that
                    whole-scheme returns cannot be isolated to one manager
attribution_note  : role/co-manager caveat shown beside the source
manager_aliases   : semicolon-separated alternate searchable names

The dataset is intentionally small and transparent, not an industry-wide
census. Extend it only with source-backed rows; each mapping remains auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import pandas as pd
from pathlib import Path

_DATA_CANDIDATES = [
    Path(__file__).parent / "data" / "managers.csv",
    Path(__file__).parent.parent / "data" / "managers.csv",
    Path.cwd() / "data" / "managers.csv",
]


def _resolve_path() -> Path:
    for p in _DATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("managers.csv not found in navpy/data/")


def _load() -> pd.DataFrame:
    df = pd.read_csv(_resolve_path())
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["end"] = df["end"].astype(str).str.strip().str.lower()
    df["end_date"] = df["end"].map(
        lambda v: pd.Timestamp.today().normalize() if v == "present" else pd.Timestamp(v)
    )
    return df


@dataclass
class Tenure:
    scheme_code: int
    scheme_name: str
    category: str
    start: pd.Timestamp
    end: pd.Timestamp
    role: str
    confidence: str
    source: str
    start_precision: str = "day"
    end_precision: str = "day"
    attribution_scope: str = "unknown"
    attribution_note: str = ""
    source_url: str = ""
    corroborating_url: str = ""

    @property
    def is_current(self) -> bool:
        return self.end >= pd.Timestamp.today().normalize()

    def years(self) -> float:
        return (self.end - self.start).days / 365.25


@dataclass
class Manager:
    name: str
    tenures: List[Tenure] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.tenures)

    @property
    def current_schemes(self) -> List[Tenure]:
        return [t for t in self.tenures if t.is_current]

    def total_years_managed(self) -> float:
        return sum(t.years() for t in self.tenures)


def search_managers(query: str) -> List[str]:
    """Return manager names containing `query` (case-insensitive)."""
    df = _load()
    q = query.strip().lower()
    names = df["manager"].str.lower().str.contains(q, na=False)
    aliases = df.get("manager_aliases", pd.Series("", index=df.index))
    alias_matches = aliases.fillna("").astype(str).str.lower().str.contains(q, na=False)
    matches = df[names | alias_matches]
    return sorted(matches["manager"].unique().tolist())


def list_managers() -> List[str]:
    """All manager names in the dataset."""
    df = _load()
    return sorted(df["manager"].unique().tolist())


def get_manager(name: str) -> Manager:
    """
    Resolve a manager name to a Manager object with all tenures.

    Matches case-insensitively on the full name; raises KeyError if not found.
    """
    df = _load()
    q = name.strip().lower()
    rows = df[df["manager"].str.lower() == q]
    if rows.empty and "manager_aliases" in df.columns:
        alias_series = df["manager_aliases"].fillna("").astype(str)
        exact_alias = alias_series.apply(
            lambda value: q in [part.strip().lower() for part in value.split(";")]
        )
        rows = df[exact_alias]
    if rows.empty:
        # Search canonical names, then aliases, for partial input.
        name_match = df["manager"].str.lower().str.contains(q, na=False)
        aliases = df.get("manager_aliases", pd.Series("", index=df.index))
        alias_match = aliases.fillna("").astype(str).str.lower().str.contains(q, na=False)
        rows = df[name_match | alias_match]
    if rows.empty:
        avail = ", ".join(sorted(df["manager"].unique().tolist())[:10])
        raise KeyError(f"No manager '{name}' in dataset. Available (sample): {avail}")
    tenures = [
        Tenure(
            scheme_code=int(r["scheme_code"]),
            scheme_name=str(r["scheme_name"]),
            category=str(r.get("category", "")),
            start=r["start"],
            end=r["end_date"],
            role=str(r.get("role", "")),
            confidence=str(r.get("confidence", "medium")),
            source=str(r.get("source", "")),
            start_precision=str(r.get("start_precision", "day")),
            end_precision=str(r.get("end_precision", "day")),
            attribution_scope=str(r.get("attribution_scope", "unknown")),
            attribution_note=str(r.get("attribution_note", "")),
            source_url=str(r.get("source_url", "")),
            corroborating_url=str(r.get("corroborating_url", "")),
        )
        for _, r in rows.iterrows()
    ]
    # sort by start date
    tenures.sort(key=lambda t: t.start)
    alias_value = rows.iloc[0].get("manager_aliases", "")
    aliases = [part.strip() for part in str(alias_value).split(";")
               if part.strip() and part.strip().lower() != q]
    return Manager(name=rows.iloc[0]["manager"], tenures=tenures,
                   aliases=aliases)
