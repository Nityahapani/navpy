# navpy — Revival & Accuracy Plan

> Audit performed 2026-12-20. Goal: turn the abandoned "fund-manager screener" sketch
> into a *fully accurate* tool.

## Status (updated 2026-12-20)

**Decisions locked (via ask_user):** manager-focused ONLY · publish GitHub + Pages
(no PyPI) · verify manager data accuracy via research (mfdata.in confirmed dead) ·
reliable risk-free = RBI 91-day T-bill · Pages preview must be exceptionally
aesthetic · keep committing as work proceeds.

**Done:**
- `rf.py` — RBI 91-day T-bill cut-off series (bundled CSV, 1993→Sep 2026), `rf_on`/`rf_series`/`source`. Replaces hardcoded 6.5%.
- `benchmarks.py` — rewritten to AMFI index-fund NAV proxies (no yfinance); category-aware auto-selection; `benchmark_for_category`.
- `managers.py` — curated, citable `manager→scheme→tenure` dataset (`data/managers.csv`) with confidence+source; resolver API.
- `manager_engine.py` — per-tenure attribution (CAGR/vol/MDD/Calmar + alpha/beta/IR/up-down capture/hit-rate vs category benchmark) and aggregate `screen()`. Weighting uses actual observed NAV years, separately reports assigned tenure dates and NAV dates/count, and matches RBI yields to return dates for alpha/beta.
- `analytics.py` — default risk-free now date-appropriate RBI T-bill instead of 0.065.
- `core.py` — validates requested plan against the actual scheme; fixed splice ambiguity; splice now switches at the Direct plan's real first NAV (not 2013).
- `cli.py` — added `manager list/search/card/screen`; fixed bare-query dispatch.
- 17 new tests (`tests/test_manager.py`); full suite green (126+17).

**Pages:** interactive manager research app is in `site/`; its build script reads the canonical manager dataset and calls the same Python attribution engine as the CLI. The deployed app supports partial-name search, filters, manager scorecards, tenure provenance, observed NAV coverage, and aggregate comparison. Scorecard JSON is regenerated on deploy and weekly—there are no manager names or ranking values embedded in the UI. First public deploy still requires Settings → Pages → Source: **GitHub Actions**; the available token cannot change that repository setting. PyPI publishing is disabled per the project decision.

**Remaining:** expand manager dataset; inception-aware periods; configurable clean threshold with audit log.

---

## 1. What exists today (audit)

**Working engine (verified live against `api.mfapi.in`):**
- `fetch` — pulls full NAV history from mfapi.in (keyless, CORS-enabled, works).
- `clean` / `cache` — date parsing, bad-row filtering, 24h disk cache.
- `search` / `resolve` / `resolve_pair` — name↔scheme-code resolution.
- `splice` — Regular(pre-2013) + Direct(post-2013) series stitching.
- `analytics` — CAGR, vol, max drawdown, rolling returns/Sharpe/Sortino/alpha/beta,
  VaR/CVaR, drawdown table, regime & period returns, etc.
- `compare` — fund vs one or more benchmarks.
- `benchmarks` — Yahoo Finance tickers for Indian indices.
- `cli` + `models` + 126 tests (unit + `@pytest.mark.live`) + 3 GitHub Actions workflows.

**Live sanity check (Mirae Asset Large Cap, 5y, Direct):** CAGR 9.60%, Vol 13.54%,
MaxDD −16.72%, 1,232 rows. Numbers are plausible → the analytics core is sound.

**Token:** configured on `origin` with `contents` (admin/push ✅), `workflows` ✅, and
`pages` permission present (repo has no Pages site yet — we can add one for docs).

---

## 2. Accuracy problems found (concrete)

### A. Core data-integrity bugs (must fix)
1. **Plan/code mislabeling** — `get("107578", plan="direct")` fetches scheme 107578
   (a *Regular* plan) but trusts the requested `plan` label and reports `plan="direct"`.
   Plan is never validated against the actual scheme. Easy to return wrong-plan data
   with a confident-but-wrong label.
2. **Splice path broken for plain fund names** — default `plan="splice"` calls
   `resolve()`, which can't pick between Regular/Direct for a name and raises
   `AmbiguousSchemeError` (or prompts) in non-interactive use. The README's *first*
   example would prompt a user. Also `core.get` re-resolves the scheme twice
   (`resolve` + `resolve_pair`) — redundant and can mismatch codes.
3. **Hardcoded 2013-01-01 splice date** — switches Regular→Direct at a fixed date
   regardless of when the Direct plan actually launched. If Direct started in 2014,
   the 2013–2014 window is silently missing; Regular's post-2013 history is ignored.
4. **`resolve_pair` requires "Growth" in the scheme name** — AMFI names that omit
   "Growth" yield `(None, None)` → splice silently degrades to a single plan.

### B. Benchmark accuracy (the "compare" feature)
5. **Wrong/placeholder tickers** — `nifty_largecap50` is named *"Nifty Largecat 250"*
   with ticker `^NSEI` (duplicate of `nifty50`); `nifty_infra` exists in code but is
   missing from the README/alias map; many `.NS` Nifty sub-index tickers
   (`NIFTYMIDCAP100.NS`, `NIFTYSMLCAP100.NS`, `NIFTYLARGEMID250.NS`,
   `NIFTYMCAP50_25_25.NS`, `NIFTYFMCG.NS`, `NIFTYPHARMA.NS`, `NIFTYINFRA.NS`) are
   likely invalid on Yahoo Finance.
6. **yfinance is unreliable** — verified: Yahoo returned HTTP 429 (rate-limited) for
   *every* ticker from this server IP, and several Indian index tickers don't exist on
   Yahoo at all → benchmark comparisons silently fail or use the wrong series. This is
   the single biggest threat to "fully accurate" benchmarking.
7. **Fix direction:** source benchmarks from **AMFI-sourced index-fund/ETF NAVs**
   (via mfapi, zero external dependency) as TRI proxies, or a dedicated index API; and
   **auto-select the category-appropriate benchmark** from `scheme_category` instead of
   forcing the user to guess.

### C. Methodology / consistency
8. **Static 6.5% risk-free rate** hardcoded in Sharpe/Sortino/alpha across
   `models`, `compare`, and `analytics`. Should use a dated risk-free series
   (e.g., 91-day T-bill) or at least be configurable.
9. **Sharpe definition inconsistency** — `compare` uses `(CAGR−rf)/vol` (point-to-point)
   while `analytics.rolling_sharpe` uses mean excess daily return. Pick one definition
   and document it (the CAGR version overstates in volatile series).
10. **Silent data deletion** — `clean_nav` drops any single-day move >50%, which can
    erase legitimate post-corporate-action NAVs and leave gaps. Make the threshold
    configurable and log what's dropped.
11. **"Since Inception" bug** — `period_returns` uses the filtered series' first date,
    not the true inception date.

### D. The fund-manager vision gap (the actual product)
12. **AMFI/mfapi.in has NO fund-manager names or tenures.** The existing
    "Fund Manager Career Pipeline" is *manual* — the user must hand-supply scheme codes
    and start/end dates. It cannot screen managers. This is the central gap vs your goal.
13. **Candidate manager-data source:** `mfdata.in` exposes
    `/families/{id}/people` (manager name, `start_date`, `tenure_years`). The API
    **exists** (confirmed in docs) but was returning **522 (down)** at audit time →
    reliability risk. Plan: a pluggable `managers` data layer with (a) an mfdata.in
    adapter, (b) a curated local dataset (CSV/JSON) we seed and let the community
    extend, and (c) manual overrides.

---

## 3. Target architecture (a *fully accurate* fund-manager screener)

```
navpy/
  data/
    nav.py          # mfapi.in NAV (exists, fix plan/splice bugs)
    benchmarks.py   # AMFI index-fund NAV backend + optional yfinance (exists, fix tickers)
    managers.py     # NEW: pluggable manager source (mfdata.in / curated CSV / manual)
  analytics.py      # exists; consistent Sharpe/rf; configurable cleaning
  manager.py        # NEW: manager scorecard + screen()
  compare.py, core.py, search.py, splice.py, cli.py, models.py  # existing, hardened
```

**Manager attribution flow:**
`manager name` → resolve to person → enumerate `(scheme, start, end)` tenures →
fetch NAV windows → per-tenure metrics (CAGR, alpha vs *category* benchmark, MDD,
up/down capture) → aggregate into a **manager scorecard**: consistency (hit-rate across
tenures), "impact" (excess return *while managing*), tenure-weighted stats.

**New API surface:**
```python
navpy.manager_scorecard("Rajeev Thakkar")   # full career scorecard
navpy.screen(min_tenure_years=5, sort_by="weighted_cagr_pct")  # the screener
navpy.get_manager("Taher Badshah")          # raw tenure data
```

---

## 4. Phased implementation plan

- **Phase 0 — Repo hygiene.** Token already configured. Add this plan, bump dev deps,
  confirm `pytest` is green, clean stale `.DS_Store`/`.gitattributes`.
- **Phase 1 — Data-integrity fixes (A).** Validate requested plan against actual scheme;
  fix splice disambiguation; replace hardcoded 2013 date with the *actual* Direct-plan
  launch (earliest Direct NAV); make `resolve_pair` plan-agnostic. Add regression tests.
- **Phase 2 — Benchmark overhaul (B, #7).** Verify/replace every ticker; add AMFI
  index-NAV benchmark backend; auto category benchmark; make yfinance optional.
- **Phase 3 — Methodology (C).** Configurable/dated risk-free rate; one Sharpe
  definition; configurable cleaning with audit logging; inception-aware periods.
- **Phase 4 — Manager layer (D, #13).** Pluggable manager source; mfdata.in adapter +
  curated seed dataset; `manager()` scorecard + `screen()`; CLI commands.
- **Phase 5 — Docs / QA / Release.** GitHub Pages docs site (token allows); expand tests
  (mocked manager pipeline); publish workflow *(needs PyPI Trusted Publisher secrets —
  not in this token; flag below).*

---

## 5. Decisions I need from you before building

1. **Manager-data source** — rely on mfdata.in (when up) + a curated CSV we maintain,
   or do you have a preferred/licensed source (Value Research, Morningstar, AMFI docs)?
2. **Scope** — manager-focused only, or also fund-level screening?
3. **Publishing** — keep PyPI publishing (needs PyPI secrets not in this token) or just
   GitHub + a Pages docs site?
4. **Risk-free rate** — use a real 91-day T-bill series (needs a source) or a sensible
   configurable default?
