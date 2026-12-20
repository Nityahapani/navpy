"""
navpy command-line interface.

Usage:
    navpy "Mirae Asset Large Cap" --start 3y
    navpy "107578" --start 2018-01-01 --end 2023-12-31
    navpy "DSP Flexi Cap" --plan direct --output nav.csv
    navpy search "mirae"
    navpy cache info
    navpy cache clear
"""

from __future__ import annotations
import argparse
import sys


def _print_table(data, scheme_name, plan, max_rows=30):
    """Print a formatted NAV table to terminal."""
    rows = data.head(max_rows)
    total = len(data)
    truncated = total > max_rows

    col_w = max(len(scheme_name), 40)
    sep = "─" * (col_w + 28)

    print(f"\n{'DATE':12s}  {'NAV':>14s}  {'DAILY RET':>10s}")
    print(sep)

    prev_nav = None
    for _, row in rows.iterrows():
        nav = row['nav']
        ret_str = ""
        if prev_nav is not None and prev_nav > 0:
            ret = (nav / prev_nav - 1) * 100
            ret_str = f"{ret:>+9.3f}%"
        date_str = str(row['date'].date()) if hasattr(row['date'], 'date') else str(row['date'])
        print(f"{date_str:12s}  {nav:>14.4f}  {ret_str:>10s}")
        prev_nav = nav

    print(sep)
    if truncated:
        print(f"  Showing {max_rows} of {total} records. Use --output to save all.")
    else:
        print(f"  {total} records  |  Plan: {plan}")
    print()


def cmd_get(args):
    """Execute the get command."""
    from .core import get
    from .exceptions import NavpyError

    try:
        result = get(
            query=args.query,
            start=args.start or None,
            end=args.end or None,
            plan=args.plan,
            option=args.option,
            force_refresh=args.force_refresh,
            interactive=True,
        )
    except NavpyError as e:
        print(f"\nError: {e}\n", file=sys.stderr)
        sys.exit(1)

    # Output routing
    if args.output:
        if args.output.endswith('.json'):
            result.to_json(args.output)
        else:
            result.to_csv(args.output)
        result.print_summary()
    else:
        result.print_summary()
        _print_table(result.data, result.scheme_name, result.plan, max_rows=args.rows)


def cmd_search(args):
    """Execute the search command."""
    from .search import search
    from .exceptions import NavpyError

    try:
        results = search(args.query, max_results=args.limit)
    except NavpyError as e:
        print(f"\nError: {e}\n", file=sys.stderr)
        sys.exit(1)

    if not results:
        print(f"\nNo results found for '{args.query}'.\n")
        return

    print(f"\nSearch results for '{args.query}'  ({len(results)} found):")
    print("─" * 72)
    print(f"  {'CODE':>8}  {'SCHEME NAME'}")
    print("─" * 72)
    for r in results:
        print(f"  {r.scheme_code:>8}  {r.scheme_name}")
    print("─" * 72 + "\n")


def cmd_cache(args):
    """Execute cache subcommands."""
    from . import cache as _cache

    if args.cache_cmd == "info":
        info = _cache.cache_info()
        print(f"\nCache directory : {info['cache_dir']}")
        print(f"Cached schemes  : {info['file_count']}")
        print(f"Total size      : {info['total_size_kb']} KB")
        if info['oldest_file']:
            print(f"Oldest entry    : scheme {info['oldest_file']}")
            print(f"Newest entry    : scheme {info['newest_file']}")
        print()

    elif args.cache_cmd == "clear":
        n = _cache.clear_all()
        print(f"\nCleared {n} cached entries.\n")

    elif args.cache_cmd == "invalidate":
        deleted = _cache.invalidate(args.code)
        if deleted:
            print(f"\nCache entry for '{args.code}' deleted.\n")
        else:
            print(f"\nNo cache entry found for '{args.code}'.\n")


def cmd_manager(args):
    """Execute the manager subcommand."""
    from .managers import list_managers, search_managers, get_manager
    from .manager_engine import manager_scorecard, screen
    from .exceptions import NavpyError

    if args.manager_cmd == "list":
        names = list_managers()
        print(f"\nFund managers in dataset ({len(names)}):")
        print("─" * 60)
        for n in names:
            print(f"  • {n}")
        print("─" * 60 + "\n")
        return

    if args.manager_cmd == "search":
        names = search_managers(args.query)
        if not names:
            print(f"\nNo manager matching '{args.query}'.\n")
            return
        print(f"\nManagers matching '{args.query}':")
        print("─" * 60)
        for n in names:
            print(f"  • {n}")
        print("─" * 60 + "\n")
        return

    if args.manager_cmd == "card":
        try:
            sc = manager_scorecard(args.name)
        except (KeyError, NavpyError) as e:
            print(f"\nError: {e}\n", file=sys.stderr)
            sys.exit(1)
        agg = sc.aggregate()
        print(f"\n{'='*70}\n  MANAGER SCORECARD — {sc.manager.upper()}\n{'='*70}")
        if agg:
            print(f"  Tenures analysed : {agg['n_tenures']}")
            print(f"  Total managed    : {agg['total_years']} years")
            print(f"  Weighted CAGR    : {agg['weighted_cagr_pct']}%")
            print(f"  Avg alpha        : {agg['avg_alpha_pct']}%")
            print(f"  Consistency      : {agg['consistency_pct']}% of tenures beat benchmark")
            print(f"  Avg hit-rate     : {agg['avg_hit_rate_pct']}%")
            print(f"  Best tenure      : {agg['best_tenure']}")
            print(f"  Worst tenure     : {agg['worst_tenure']}")
        print(f"\n  {'SCHEME':<34}{'YRS':>5}{'CAGR%':>8}{'ALPHA%':>8}{'BETA':>7}{'HIT%':>7}")
        print("  " + "─" * 69)
        for t in sc.tenures:
            nm = t.scheme_name[:33]
            print(f"  {nm:<34}{t.years:>5}{t.cagr:>8}{t.alpha:>8}{t.beta:>7}{t.hit_rate:>7}")
        print()
        return

    if args.manager_cmd == "screen":
        try:
            df = screen(
                min_tenure_years=args.min_years,
                min_confidence=args.confidence,
                category=args.category,
                sort_by=args.sort_by,
            )
        except NavpyError as e:
            print(f"\nError: {e}\n", file=sys.stderr)
            sys.exit(1)
        if df.empty:
            print("\nNo managers match the screen.\n")
            return
        print(f"\nMANAGER SCREEN — ranked by {args.sort_by}\n" + "─" * 78)
        cols = ["manager", "n_tenures", "total_years", "weighted_cagr_pct",
                "avg_alpha_pct", "consistency_pct", "avg_hit_rate_pct"]
        print(df[cols].to_string(index=False))
        print()
        return

    print("Usage: navpy manager {list|search|card|screen} ...")


def main():
    parser = argparse.ArgumentParser(
        prog='navpy',
        description='Fetch day-wise NAV data for Indian mutual funds.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  navpy "Mirae Asset Large Cap" --start 3y
  navpy "107578" --start 2015-01-01 --end 2020-12-31
  navpy "DSP Flexi Cap" --plan direct --output nav.csv
  navpy "HDFC Flexi Cap" --start 5y --output hdfc.json
  navpy search "mirae asset"
  navpy cache info
  navpy cache clear
        """,
    )

    sub = parser.add_subparsers(dest='command')

    # ── get (default command) ──────────────────────────────────────────────
    get_p = sub.add_parser('get', help='Fetch NAV data for a fund')
    get_p.add_argument('query',
                       help='Fund name, keyword, or AMFI scheme code')
    get_p.add_argument('--start', default=None,
                       help="Start date: YYYY-MM-DD, '1y', '3y', '5y', '6m', 'ytd', 'max'")
    get_p.add_argument('--end', default=None,
                       help="End date: YYYY-MM-DD or shorthand (default: today)")
    get_p.add_argument('--plan', default='splice',
                       choices=['splice', 'direct', 'regular'],
                       help="Which plan to use (default: splice)")
    get_p.add_argument('--option', default='growth',
                       choices=['growth', 'idcw'],
                       help="Growth or IDCW option (default: growth)")
    get_p.add_argument('--output', '-o', default=None,
                       help="Save to file: path.csv or path.json")
    get_p.add_argument('--force-refresh', '-f', action='store_true',
                       help="Bypass cache and fetch fresh data")
    get_p.add_argument('--rows', type=int, default=30,
                       help="Max rows to display in terminal (default: 30)")

    # ── search ────────────────────────────────────────────────────────────
    search_p = sub.add_parser('search', help='Search for fund schemes by name')
    search_p.add_argument('query', help='Fund name or keyword to search')
    search_p.add_argument('--limit', type=int, default=20,
                          help='Maximum results to show (default: 20)')

    # ── cache ─────────────────────────────────────────────────────────────
    cache_p = sub.add_parser('cache', help='Manage local NAV cache')
    cache_sub = cache_p.add_subparsers(dest='cache_cmd')
    cache_sub.add_parser('info', help='Show cache statistics')
    cache_sub.add_parser('clear', help='Delete all cached entries')
    inv_p = cache_sub.add_parser('invalidate', help='Delete cache for one scheme')
    inv_p.add_argument('code', help='AMFI scheme code to invalidate')

    # ── manager ───────────────────────────────────────────────────────────
    mgr_p = sub.add_parser('manager', help='Fund-manager screener & attribution')
    mgr_sub = mgr_p.add_subparsers(dest='manager_cmd')
    mgr_sub.add_parser('list', help='List all managers in the dataset')
    mgr_search = mgr_sub.add_parser('search', help='Search managers by name')
    mgr_search.add_argument('query', help='Name fragment to match')
    mgr_card = mgr_sub.add_parser('card', help='Full attribution scorecard for a manager')
    mgr_card.add_argument('name', help='Exact or substring manager name')
    mgr_screen = mgr_sub.add_parser('screen', help='Rank managers by attribution metrics')
    mgr_screen.add_argument('--min-years', type=float, default=0.0,
                            help='Minimum tenure length in years (default: 0)')
    mgr_screen.add_argument('--confidence', default='medium',
                            choices=['medium', 'high'],
                            help='Minimum tenure confidence (default: medium)')
    mgr_screen.add_argument('--category', default=None,
                            help='Filter by category substring')
    mgr_screen.add_argument('--sort-by', default='weighted_cagr_pct',
                            choices=['weighted_cagr_pct', 'avg_alpha_pct',
                                     'consistency_pct', 'avg_hit_rate_pct',
                                     'total_years'],
                            help='Column to rank by (default: weighted_cagr_pct)')

    # ── Handle bare query (no subcommand) ─────────────────────────────────
    # Allow: navpy "Fund Name" --start 3y   (without the 'get' keyword).
    # argparse subparsers otherwise reject the fund name as an invalid subcommand,
    # so detect it up front and prepend 'get'.
    KNOWN_CMDS = {"get", "search", "cache", "manager"}
    argv = sys.argv[1:]
    if argv and argv[0] not in KNOWN_CMDS and not argv[0].startswith("-"):
        sys.argv.insert(1, "get")

    args = parser.parse_args()

    if args.command == "get":
        cmd_get(args)
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "cache":
        if not args.cache_cmd:
            cache_p.print_help()
        else:
            cmd_cache(args)
    elif args.command == "manager":
        if not args.manager_cmd:
            mgr_p.print_help()
        else:
            cmd_manager(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
