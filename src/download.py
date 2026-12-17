"""Download and inspect MOENV AQX_P_15 hourly air quality historical data (Issue #3).

Data source:
    Ministry of Environment (Taiwan) Open Data Platform
    Dataset ID: AQX_P_15 (空氣品質監測小時值)
    https://data.moenv.gov.tw/en/dataset/detail/AQX_P_15

Authentication:
    Set the ``MOENV_API_KEY`` environment variable (or pass ``--api-key``).
    Never commit API keys to git.

CLI usage:
    # Download candidate stations for 2023-01..2025-12 (concurrently)
    uv run python -m src.download download --start 2023-01 --end 2025-12 --workers 4

    # Inspect available itemengname items and candidate station completeness
    uv run python -m src.download inspect
"""

from __future__ import annotations

import argparse
import calendar
import csv
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

API_BASE_URL = "https://data.moenv.gov.tw/api/v2/aqx_p_15"
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_START_MONTH = "2023-01"
DEFAULT_END_MONTH = "2025-12"
DEFAULT_CANDIDATE_SITES = ("板橋", "古亭", "忠明")
DEFAULT_PAGE_LIMIT = 1000
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_WORKERS = 4

EXPECTED_RAW_ITEMS = (
    "PM2.5",
    "PM10",
    "O3",
    "NO2",
    "CO",
    "SO2",
    "AMB_TEMP",
    "RH",
    "WIND_SPEED",
    "WIND_DIREC",
)

RAW_MONITOR_VALUE_COLUMNS = tuple(f"monitorvalue{h:02d}" for h in range(24))


def iter_year_months(start_month: str, end_month: str) -> list[tuple[int, int]]:
    """Return inclusive list of ``(year, month)`` tuples between ``YYYY-MM`` bounds."""
    try:
        start_y, start_m = (int(part) for part in start_month.split("-"))
        end_y, end_m = (int(part) for part in end_month.split("-"))
    except ValueError as exc:
        raise ValueError(
            f"Invalid month format ({start_month!r}, {end_month!r}); expected 'YYYY-MM'."
        ) from exc

    if not (1 <= start_m <= 12 and 1 <= end_m <= 12):
        raise ValueError(
            f"Month must be between 01 and 12, got {start_month!r}..{end_month!r}."
        )
    if (start_y, start_m) > (end_y, end_m):
        raise ValueError(
            f"start_month ({start_month}) must be <= end_month ({end_month})."
        )

    months: list[tuple[int, int]] = []
    year, month = start_y, start_m
    while (year, month) <= (end_y, end_m):
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def month_date_bounds(year: int, month: int) -> tuple[str, str]:
    """Return ``('YYYY-MM-01', 'YYYY-MM-<last_day>')`` for ``(year, month)``."""
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}"


def build_moenv_filters(
    start_date: str,
    end_date: str,
    site: str | None = None,
) -> str:
    """Build MOENV API v2 ``filters`` expression for date range and optional site."""
    parts = [f"monitordate,GE,{start_date}", f"monitordate,LE,{end_date}"]
    if site is not None:
        parts.insert(0, f"sitename,EQ,{site}")
    return "|".join(parts)


def _resolve_api_key(api_key: str | None) -> str:
    key = (api_key or os.environ.get("MOENV_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "MOENV API key is required. Register at https://data.moenv.gov.tw/ "
            "and set the MOENV_API_KEY environment variable (or pass --api-key)."
        )
    return key


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    *,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> requests.Response:
    """GET ``url`` with exponential backoff on transient HTTP / network errors."""
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response
            if response.status_code in (429, 500, 502, 503, 504):
                last_error = requests.HTTPError(
                    f"HTTP {response.status_code}: {response.text[:200]}",
                    response=response,
                )
            else:
                response.raise_for_status()
        except requests.RequestException as exc:
            last_error = exc

        if attempt + 1 < max_retries:
            time.sleep(backoff_seconds * (2**attempt))

    assert last_error is not None
    raise last_error


def _parse_csv_rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    """Parse UTF-8 (with optional BOM) CSV text into ``(fieldnames, rows)``."""
    cleaned = text.lstrip("\ufeff").strip()
    if not cleaned:
        return [], []
    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        return [], []
    fieldnames = [name.strip().lower() for name in reader.fieldnames]
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        row = {
            k.strip().lower(): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k is not None
        }
        rows.append(row)
    return fieldnames, rows


def fetch_month_rows(
    year: int,
    month: int,
    *,
    api_key: str,
    sites: Iterable[str] | None = DEFAULT_CANDIDATE_SITES,
    limit: int = DEFAULT_PAGE_LIMIT,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = 3,
) -> tuple[list[str], list[dict[str, str]]]:
    """Fetch rows for one ``(year, month)`` from MOENV ``AQX_P_15`` API.

    Note: MOENV API v2 ignores ``year_month`` on ``aqx_p_15`` and requires
    ``filters=monitordate,GE,...|monitordate,LE,...`` to scope by date.
    """
    start_date, end_date = month_date_bounds(year, month)
    owns_session = session is None
    sess = session or requests.Session()

    site_list = [s.strip() for s in sites if s.strip()] if sites is not None else []
    filter_targets: list[str | None] = site_list if site_list else [None]

    fieldnames: list[str] = []
    all_rows: list[dict[str, str]] = []
    try:
        for site in filter_targets:
            offset = 0
            filters = build_moenv_filters(start_date, end_date, site=site)
            while True:
                params: dict[str, Any] = {
                    "format": "csv",
                    "filters": filters,
                    "limit": limit,
                    "offset": offset,
                    "api_key": api_key,
                }

                response = _request_with_retry(
                    sess,
                    API_BASE_URL,
                    params,
                    timeout=timeout,
                    max_retries=max_retries,
                )
                page_fields, page_rows = _parse_csv_rows(response.text)
                if page_fields and not fieldnames:
                    fieldnames = page_fields
                if not page_rows:
                    break

                # Guard against API returning out-of-range dates if filters ever change.
                # Normalize timestamps like "2022-03-31 00:00:00" to "YYYY-MM-DD" via [:10].
                in_range = [
                    r
                    for r in page_rows
                    if start_date <= r.get("monitordate", "")[:10] <= end_date
                ]
                all_rows.extend(in_range)

                if len(page_rows) < limit:
                    break
                # Stop early if server returned descending dates already older than start_date.
                page_dates = [
                    r.get("monitordate", "")[:10]
                    for r in page_rows
                    if r.get("monitordate")
                ]
                if page_dates and max(page_dates) < start_date:
                    break
                offset += limit
    finally:
        if owns_session:
            sess.close()

    return fieldnames, all_rows


def _download_single_month(
    year: int,
    month: int,
    *,
    out_dir: Path,
    api_key: str,
    sites: list[str] | None,
    force: bool,
    limit: int,
    session: requests.Session | None = None,
) -> tuple[Path | None, int, bool]:
    """Download one month CSV; returns ``(path, num_rows, skipped)``."""
    dest = out_dir / f"AQX_P_15_{year:04d}_{month:02d}.csv"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest, 0, True

    fieldnames, rows = fetch_month_rows(
        year,
        month,
        api_key=api_key,
        sites=sites,
        limit=limit,
        session=session,
    )
    if not rows:
        return None, 0, False

    tmp_dest = dest.with_suffix(".csv.tmp")
    with tmp_dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_dest.replace(dest)
    return dest, len(rows), False


def download_range(
    start_month: str = DEFAULT_START_MONTH,
    end_month: str = DEFAULT_END_MONTH,
    *,
    output_dir: str | Path = DEFAULT_RAW_DIR,
    api_key: str | None = None,
    sites: Iterable[str] | None = DEFAULT_CANDIDATE_SITES,
    force: bool = False,
    limit: int = DEFAULT_PAGE_LIMIT,
    max_workers: int = DEFAULT_MAX_WORKERS,
    session: requests.Session | None = None,
    verbose: bool = True,
) -> list[Path]:
    """Download monthly ``AQX_P_15`` CSV files into ``output_dir`` concurrently."""
    resolved_key = _resolve_api_key(api_key)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    months = iter_year_months(start_month, end_month)
    site_list = [s.strip() for s in sites if s.strip()] if sites is not None else None
    total = len(months)
    saved_paths: list[Path] = []

    # Use sequential execution when a custom session is injected (e.g. unit tests) or workers <= 1.
    if session is not None or max_workers <= 1:
        for idx, (year, month) in enumerate(months, start=1):
            path, nrows, skipped = _download_single_month(
                year,
                month,
                out_dir=out_dir,
                api_key=resolved_key,
                sites=site_list,
                force=force,
                limit=limit,
                session=session,
            )
            if path is not None:
                saved_paths.append(path)
                if verbose:
                    status = "skipped (exists)" if skipped else f"{nrows} rows"
                    print(f"[{idx}/{total}] {year:04d}-{month:02d}: {status}", flush=True)
            elif verbose:
                print(f"[{idx}/{total}] {year:04d}-{month:02d}: no rows returned", file=sys.stderr, flush=True)
        return saved_paths

    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _download_single_month,
                year,
                month,
                out_dir=out_dir,
                api_key=resolved_key,
                sites=site_list,
                force=force,
                limit=limit,
                session=None,
            ): (year, month)
            for year, month in months
        }
        results: dict[tuple[int, int], Path] = {}
        for future in as_completed(future_map):
            year, month = future_map[future]
            path, nrows, skipped = future.result()
            completed += 1
            if path is not None:
                results[(year, month)] = path
                if verbose:
                    status = "skipped (exists)" if skipped else f"{nrows} rows"
                    print(f"[{completed}/{total}] {year:04d}-{month:02d}: {status}", flush=True)
            elif verbose:
                print(
                    f"[{completed}/{total}] {year:04d}-{month:02d}: no rows returned",
                    file=sys.stderr,
                    flush=True,
                )

    for ym in months:
        if ym in results:
            saved_paths.append(results[ym])
    return saved_paths


def inspect_raw_dir(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    expected_items: Iterable[str] = EXPECTED_RAW_ITEMS,
    candidate_sites: Iterable[str] | None = DEFAULT_CANDIDATE_SITES,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Inspect downloaded ``AQX_P_15`` CSV files for items and station completeness."""
    root = Path(raw_dir)
    csv_files = sorted(root.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {root}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        df.columns = [c.strip().lower() for c in df.columns]
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    if "itemengname" not in combined.columns or "sitename" not in combined.columns:
        raise ValueError(
            f"Raw CSV files missing required columns 'sitename'/'itemengname': "
            f"{list(combined.columns)}"
        )

    combined["itemengname"] = combined["itemengname"].astype(str).str.strip()
    combined["sitename"] = combined["sitename"].astype(str).str.strip()
    if "monitordate" in combined.columns:
        combined["monitordate"] = combined["monitordate"].astype(str).str.strip().str.slice(0, 10)
        if start_date is not None:
            combined = combined[combined["monitordate"] >= start_date]
        if end_date is not None:
            combined = combined[combined["monitordate"] <= end_date]

    expected_list = list(expected_items)
    available_items = sorted(combined["itemengname"].dropna().unique().tolist())
    missing_items = [item for item in expected_list if item not in available_items]

    value_cols = [c for c in RAW_MONITOR_VALUE_COLUMNS if c in combined.columns]
    sites_to_check = (
        list(candidate_sites)
        if candidate_sites is not None
        else sorted(combined["sitename"].dropna().unique().tolist())
    )

    station_summary: dict[str, dict[str, Any]] = {}
    for site in sites_to_check:
        sub = combined[combined["sitename"] == site]
        if sub.empty:
            station_summary[site] = {
                "rows": 0,
                "date_min": None,
                "date_max": None,
                "missing_items": list(expected_list),
                "valid_rate": 0.0,
            }
            continue

        site_items = set(sub["itemengname"].unique())
        site_missing = [item for item in expected_list if item not in site_items]

        expected_sub = sub[sub["itemengname"].isin(expected_list)]
        if not expected_sub.empty and value_cols:
            vals = expected_sub[value_cols].apply(pd.to_numeric, errors="coerce")
            valid_rate = float(vals.notna().to_numpy().mean())
        else:
            valid_rate = 0.0

        dates = (
            sub["monitordate"].dropna().astype(str).str.strip()
            if "monitordate" in sub.columns
            else pd.Series(dtype=str)
        )
        station_summary[site] = {
            "rows": int(len(sub)),
            "date_min": dates.min() if not dates.empty else None,
            "date_max": dates.max() if not dates.empty else None,
            "missing_items": site_missing,
            "valid_rate": valid_rate,
        }

    return {
        "num_files": len(csv_files),
        "total_rows": int(len(combined)),
        "available_items": available_items,
        "missing_expected_items": missing_items,
        "stations": station_summary,
    }


def format_inspection_report(report: dict[str, Any]) -> str:
    """Format the dictionary returned by :func:`inspect_raw_dir` for terminal output."""
    lines = [
        f"Files scanned: {report['num_files']} (total rows: {report['total_rows']})",
        f"Available itemengname ({len(report['available_items'])}): "
        f"{', '.join(report['available_items'])}",
        f"Missing expected items: "
        f"{', '.join(report['missing_expected_items']) if report['missing_expected_items'] else 'None'}",
        "",
        "Station completeness (expected 10 items):",
        "station |      rows | date_min   .. date_max   | valid_rate | missing_items",
        "--------+-----------+--------------------------+------------+--------------",
    ]
    for site, info in report["stations"].items():
        missing_str = ", ".join(info["missing_items"]) if info["missing_items"] else "None"
        dmin = info["date_min"] or "-"
        dmax = info["date_max"] or "-"
        lines.append(
            f"{site:>7} | {info['rows']:9d} | {dmin:10s} .. {dmax:10s} | "
            f"{info['valid_rate'] * 100:9.2f}% | {missing_str}"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.download",
        description="Download and inspect MOENV AQX_P_15 air quality historical data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download monthly CSV files from MOENV API")
    p_dl.add_argument("--start", default=DEFAULT_START_MONTH, help="Start month (YYYY-MM)")
    p_dl.add_argument("--end", default=DEFAULT_END_MONTH, help="End month (YYYY-MM)")
    p_dl.add_argument("--output-dir", default=str(DEFAULT_RAW_DIR), help="Output directory")
    p_dl.add_argument(
        "--sites",
        nargs="+",
        default=list(DEFAULT_CANDIDATE_SITES),
        help="Station names to filter (pass 'all' to download all stations)",
    )
    p_dl.add_argument("--api-key", default=None, help="MOENV API key (defaults to MOENV_API_KEY)")
    p_dl.add_argument("--force", action="store_true", help="Re-download existing monthly files")
    p_dl.add_argument("--limit", type=int, default=DEFAULT_PAGE_LIMIT, help="API page size")
    p_dl.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Number of concurrent download workers",
    )

    p_inspect = sub.add_parser("inspect", help="Inspect downloaded raw CSV files")
    p_inspect.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="Raw CSV directory")
    p_inspect.add_argument(
        "--sites",
        nargs="+",
        default=list(DEFAULT_CANDIDATE_SITES),
        help="Candidate stations to summarize (pass 'all' for all stations in files)",
    )
    p_inspect.add_argument("--start-date", default=None, help="Optional start date (YYYY-MM-DD)")
    p_inspect.add_argument("--end-date", default=None, help="Optional end date (YYYY-MM-DD)")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "download":
        sites = None if args.sites == ["all"] else args.sites
        paths = download_range(
            start_month=args.start,
            end_month=args.end,
            output_dir=args.output_dir,
            api_key=args.api_key,
            sites=sites,
            force=args.force,
            limit=args.limit,
            max_workers=args.workers,
        )
        print(f"Downloaded/verified {len(paths)} monthly files in {args.output_dir}")
    elif args.command == "inspect":
        sites = None if args.sites == ["all"] else args.sites
        report = inspect_raw_dir(
            raw_dir=args.raw_dir,
            candidate_sites=sites,
            start_date=args.start_date,
            end_date=args.end_date,
        )
        print(format_inspection_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
