"""
Core navpy API — the main get() entry point.
"""

from __future__ import annotations
from typing import Optional

from .models import NAVResult, SchemeInfo
from .exceptions import NoDataError
from . import fetch as _fetch
from . import clean as _clean
from . import splice as _splice
from .search import resolve


def get(
    query: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    plan: str = "splice",
    option: str = "growth",
    force_refresh: bool = False,
    interactive: bool = True,
) -> NAVResult:
    """
    Fetch day-wise NAV for a mutual fund scheme.

    Parameters
    ----------
    query : str
        Fund name (full or partial), keyword, or numeric AMFI scheme code.

    start : str, optional
        Start date. Accepts 'YYYY-MM-DD', '1y', '3y', '5y', '6m',
        'ytd', 'max', or None (full history).

    end : str, optional
        End date. Same formats as start. Defaults to today.

    plan : str, optional
        'splice' (default), 'direct', or 'regular'.

    option : str, optional
        'growth' (default) or 'idcw'.

    force_refresh : bool, optional
        Bypass local cache. Default False.

    interactive : bool, optional
        Prompt when multiple schemes match. Default True.

    Returns
    -------
    NAVResult

    Raises
    ------
    SchemeNotFoundError, NoDataError, InvalidDateError
    """
    from .clean import parse_dates

    query = str(query).strip()
    start_ts, end_ts = parse_dates(start, end)

    plan_lower = plan.lower()
    option_lower = option.lower()

    from .search import resolve, resolve_pair, is_scheme_code, resolve_code_plan, strip_plan_words

    reg_code, dir_code = "", ""

    # Resolve the correct Regular/Direct scheme code(s) for this query + plan.
    if is_scheme_code(query):
        if plan_lower == "splice":
            meta = _fetch.fetch_meta(query)
            name = (meta or {}).get("scheme_name", "").lower()
            base = strip_plan_words(name) or query
            reg_info, dir_info = resolve_pair(base)
            reg_code = reg_info.scheme_code if reg_info else (query if "regular" in name else "")
            dir_code = dir_info.scheme_code if dir_info else (query if "direct" in name else "")
        elif plan_lower == "direct":
            dir_code = resolve_code_plan(query, "direct")
        elif plan_lower == "regular":
            reg_code = resolve_code_plan(query, "regular")
    else:
        if plan_lower == "splice":
            reg_info, dir_info = resolve_pair(query)
            reg_code = reg_info.scheme_code if reg_info else ""
            dir_code = dir_info.scheme_code if dir_info else ""
        else:
            info = resolve(
                query,
                prefer=f"{plan_lower} {option_lower}",
                plan=plan_lower,
                interactive=interactive,
            )
            if plan_lower == "direct":
                dir_code = info.scheme_code
            else:
                reg_code = info.scheme_code

    # Build the NAV dataframe for the chosen plan(s).
    if plan_lower == "splice":
        if reg_code and dir_code:
            df, plan_used = _splice.splice(reg_code, dir_code, force_refresh)
        elif dir_code:
            raw = _fetch.fetch_scheme(dir_code, force_refresh)
            df = _clean.clean_nav(_clean.raw_to_dataframe(raw.get("data", [])))
            plan_used = "direct"
        elif reg_code:
            raw = _fetch.fetch_scheme(reg_code, force_refresh)
            df = _clean.clean_nav(_clean.raw_to_dataframe(raw.get("data", [])))
            plan_used = "regular"
        else:
            raise NoDataError(
                query,
                start=str(start_ts.date()) if start_ts else None,
                end=str(end_ts.date()) if end_ts else None,
            )
    elif plan_lower in ("direct", "regular"):
        code = dir_code or reg_code
        raw = _fetch.fetch_scheme(code, force_refresh)
        df = _clean.clean_nav(_clean.raw_to_dataframe(raw.get("data", [])))
        plan_used = plan_lower
    else:
        raise ValueError(
            f"Unknown plan '{plan}'. Choose from: 'splice', 'direct', 'regular'."
        )

    # Build the representative SchemeInfo from the chosen primary code.
    primary_code = dir_code or reg_code or ""
    meta = _fetch.fetch_meta(primary_code) or {}
    scheme = SchemeInfo(
        scheme_code=str(primary_code),
        scheme_name=meta.get("scheme_name", query),
        fund_house=meta.get("fund_house", ""),
        scheme_category=meta.get("scheme_category", ""),
    )

    df = _clean.apply_date_filter(df, start_ts, end_ts)

    if df.empty:
        raise NoDataError(
            scheme.scheme_code,
            start=str(start_ts.date()) if start_ts else None,
            end=str(end_ts.date()) if end_ts else None,
        )

    return NAVResult(
        scheme_code=scheme.scheme_code,
        scheme_name=scheme.scheme_name,
        plan=plan_used,
        start_date=str(df["date"].iloc[0].date()),
        end_date=str(df["date"].iloc[-1].date()),
        data=df.reset_index(drop=True),
        _reg_code=reg_code,
        _dir_code=dir_code,
    )
