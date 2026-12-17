"""Unit tests for src/download.py (Issue #3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.download import (
    EXPECTED_RAW_ITEMS,
    download_range,
    fetch_month_rows,
    format_inspection_report,
    inspect_raw_dir,
    iter_year_months,
)


def _make_csv_text(rows: list[dict[str, str]]) -> str:
    cols = [
        "siteid",
        "sitename",
        "itemid",
        "itemname",
        "itemengname",
        "itemunit",
        "monitordate",
        *[f"monitorvalue{h:02d}" for h in range(24)],
    ]
    lines = [",".join(cols)]
    for row in rows:
        lines.append(",".join(row.get(c, "10") for c in cols))
    return "\n".join(lines) + "\n"


def test_iter_year_months_inclusive_and_cross_year() -> None:
    assert iter_year_months("2022-11", "2023-02") == [
        (2022, 11),
        (2022, 12),
        (2023, 1),
        (2023, 2),
    ]


def test_iter_year_months_validation() -> None:
    with pytest.raises(ValueError):
        iter_year_months("2024-05", "2024-01")
    with pytest.raises(ValueError):
        iter_year_months("2024-13", "2024-13")


def test_fetch_month_rows_paginates_until_short_page() -> None:
    page1_rows = [
        {"siteid": "6", "sitename": "板橋", "itemengname": "PM2.5", "monitordate": "2024-01-01"},
        {"siteid": "6", "sitename": "板橋", "itemengname": "PM10", "monitordate": "2024-01-01"},
    ]
    page2_rows = [
        {"siteid": "6", "sitename": "板橋", "itemengname": "O3", "monitordate": "2024-01-01"},
    ]

    resp1 = MagicMock(status_code=200, text=_make_csv_text(page1_rows))
    resp2 = MagicMock(status_code=200, text=_make_csv_text(page2_rows))

    session = MagicMock()
    session.get.side_effect = [resp1, resp2]

    fields, rows = fetch_month_rows(
        2024,
        1,
        api_key="dummy-key",
        sites=["板橋"],
        limit=2,
        session=session,
    )
    assert "itemengname" in fields
    assert len(rows) == 3
    assert session.get.call_count == 2
    assert session.get.call_args_list[0].kwargs["params"]["offset"] == 0
    assert session.get.call_args_list[1].kwargs["params"]["offset"] == 2
    assert (
        session.get.call_args_list[0].kwargs["params"]["filters"]
        == "sitename,EQ,板橋|monitordate,GE,2024-01-01|monitordate,LE,2024-01-31"
    )


def test_download_range_skips_existing_unless_forced(tmp_path: Path) -> None:
    existing = tmp_path / "AQX_P_15_2024_01.csv"
    existing.write_text("already here\n", encoding="utf-8")

    csv_text = _make_csv_text(
        [{"siteid": "6", "sitename": "板橋", "itemengname": "PM2.5", "monitordate": "2024-02-01"}]
    )
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=200, text=csv_text)

    paths = download_range(
        "2024-01",
        "2024-02",
        output_dir=tmp_path,
        api_key="dummy-key",
        sites=["板橋"],
        force=False,
        session=session,
    )
    assert len(paths) == 2
    assert session.get.call_count == 1
    assert existing.read_text(encoding="utf-8") == "already here\n"
    assert (tmp_path / "AQX_P_15_2024_02.csv").exists()


def test_download_range_requires_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MOENV_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MOENV API key is required"):
        download_range("2024-01", "2024-01", output_dir=tmp_path)


def test_inspect_raw_dir_reports_items_and_completeness(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for item in EXPECTED_RAW_ITEMS:
        rows.append(
            {
                "siteid": "6",
                "sitename": "板橋",
                "itemengname": item,
                "monitordate": "2024-01-01",
                "monitorvalue00": "#",
            }
        )
    # 古亭 missing WIND_SPEED
    for item in EXPECTED_RAW_ITEMS:
        if item == "WIND_SPEED":
            continue
        rows.append(
            {
                "siteid": "14",
                "sitename": "古亭",
                "itemengname": item,
                "monitordate": "2024-01-01",
            }
        )

    (tmp_path / "AQX_P_15_2024_01.csv").write_text(_make_csv_text(rows), encoding="utf-8")

    report = inspect_raw_dir(tmp_path, candidate_sites=("板橋", "古亭", "忠明"))
    assert report["missing_expected_items"] == []
    assert report["stations"]["板橋"]["missing_items"] == []
    assert report["stations"]["板橋"]["valid_rate"] == pytest.approx(23 / 24)
    assert report["stations"]["古亭"]["missing_items"] == ["WIND_SPEED"]
    assert report["stations"]["忠明"]["rows"] == 0

    rendered = format_inspection_report(report)
    assert "板橋" in rendered
    assert "WIND_SPEED" in rendered
