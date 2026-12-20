"""Build the GitHub Pages app and its data snapshot from the canonical package data.

Manager names and manager tenures are never duplicated in the web source: they
come only from navpy/data/managers.csv and are serialized here at build time.
Performance is calculated by navpy.manager_engine against AMFI NAV histories.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import navpy
from navpy import benchmarks

OUT = ROOT / ".site-build"
SITE = ROOT / "site"


def _json_safe(value):
    """Convert NaN/NumPy scalars to strict JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    for item in SITE.iterdir():
        target = OUT / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        elif item.name != "data.json":
            shutil.copy2(item, target)

    manager_names = navpy.list_managers()
    managers = []
    successful_scorecards = 0
    for name in manager_names:
        manager = navpy.get_manager(name)
        try:
            card = navpy.manager_scorecard(name)
            successful_scorecards += 1
            metrics = {
                (int(item.scheme_code), item.start, item.end): item.__dict__
                for item in card.tenures
            }
            manager_error = None
            aggregate = card.aggregate()
        except Exception as exc:
            metrics = {}
            aggregate = {}
            manager_error = str(exc)[:300]

        tenures = []
        for tenure in manager.tenures:
            metric = metrics.get(
                (int(tenure.scheme_code), tenure.start.date().isoformat(),
                 tenure.end.date().isoformat()), {}
            )
            metric = {key: value for key, value in metric.items()
                      if key not in {"scheme_code", "scheme_name", "category", "start", "end",
                                     "tenure_years", "confidence"}}
            row = {
                "scheme_code": int(tenure.scheme_code),
                "scheme_name": tenure.scheme_name,
                "category": tenure.category,
                "start": tenure.start.date().isoformat(),
                "end": "present" if tenure.is_current else tenure.end.date().isoformat(),
                "role": tenure.role,
                "confidence": tenure.confidence,
                "source": tenure.source,
                "start_precision": tenure.start_precision,
                "end_precision": tenure.end_precision,
                "attribution_scope": tenure.attribution_scope,
                "attribution_note": tenure.attribution_note,
                "source_url": tenure.source_url,
                "corroborating_url": tenure.corroborating_url,
                "tenure_years": round(tenure.years(), 2),
                "nav_start": None,
                "nav_end": None,
                "nav_observations": 0,
                "years": 0.0,
                **metric,
            }
            tenures.append(row)
        managers.append({
            "name": manager.name,
            "aliases": manager.aliases,
            "tenure_count": len(tenures),
            "aggregate": aggregate,
            "tenures": tenures,
            "error": manager_error,
        })

    if manager_names and successful_scorecards == 0:
        raise RuntimeError("Could not calculate any manager scorecards; refusing to publish an empty snapshot")

    snapshot = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": navpy.__version__,
        "manager_count": len(managers),
        "tenure_count": sum(len(item["tenures"]) for item in managers),
        "scorecard_count": successful_scorecards,
        "risk_free_source": navpy.rf_source(),
        "risk_free_latest_date": str(navpy.rf_series().index.max().date()),
        "benchmark_source": "AMFI direct-growth index-fund NAVs (total-return proxies)",
        "benchmarks": {
            alias: {"name": meta["name"], "scheme_codes": meta["scheme_codes"],
                    "category": meta["category"]}
            for alias, meta in benchmarks.BENCHMARKS.items()
        },
        "managers": managers,
    }
    snapshot = _json_safe(snapshot)
    (OUT / "data.json").write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    return snapshot


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="output directory for the Pages artifact")
    args = parser.parse_args()
    OUT = args.output.resolve()
    snapshot = build()
    scored = snapshot["scorecard_count"]
    print(f"Built {OUT}: {snapshot['manager_count']} managers, "
          f"{snapshot['tenure_count']} tenures, {scored} scorecards")
    print(f"Snapshot: {snapshot['generated_at']} | RF data through {snapshot['risk_free_latest_date']}")


if __name__ == "__main__":
    main()
