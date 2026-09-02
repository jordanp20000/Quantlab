"""Dataset-agnosticism regression tests.

These tests prove QuantLab's core dataset-agnostic guarantees:

* **Filename invariance** — renaming an uploaded CSV never changes how
  the data is analysed (requirement 14).
* **Dataset independence** — two different CSVs are analysed completely
  independently; no metadata or results leak between them (requirement 15).
* **Dynamic discovery** — ``DatasetManager`` discovers datasets from the
  filesystem, whatever the asset/timeframe labels are (requirement 4).
* **Unsupported CSVs** — datasets with no usable structure are clearly
  rejected with an explanation (requirement 6).
* **BTC sample dataset** — the original BTC dataset keeps working as the
  sample/demo dataset (requirements 1 and 11).
"""

import os
from pathlib import Path

import pandas as pd
import pytest

from core.dataset_manager import DatasetManager
from core.pipeline import build_analysis_bundle
from upload import CSVUploader

# ---------------------------------------------------------------------------
# Repository-root-anchored path to the real BTC sample dataset.
# ---------------------------------------------------------------------------
BTC_SAMPLE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "BTC_1min.csv"
)


def _order_book_csv(path: Path, n: int = 6) -> Path:
    """Write a minimal valid order-book CSV and return its path."""
    lines = ["system_time,midpoint,spread,buys,sells\n"]
    for i in range(n):
        lines.append(
            f"2024-01-0{i + 1},{40000 + i},{0.1 * (i + 1)},{100 + i},{200 + i}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _ohlcv_csv(path: Path, n: int = 6) -> Path:
    """Write a minimal valid OHLCV CSV and return its path."""
    lines = ["timestamp,open,high,low,close,volume\n"]
    for i in range(n):
        c = 100 + i
        lines.append(f"2024-01-0{i + 1},{c - 1},{c + 2},{c - 3},{c},{1000 + i}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _unsupported_csv(path: Path) -> Path:
    """Write a CSV with no datetime and no numeric columns."""
    lines = ["label,color\n"]
    for i in range(4):
        lines.append(f"row{i},red\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Requirement 14: changing the filename must not change the analysis
# ---------------------------------------------------------------------------


class TestFilenameInvariance:
    """The same content under different names must analyse identically."""

    def test_plan_identical_across_filenames(self, tmp_path: Path) -> None:
        plan_a = build_analysis_bundle(
            CSVUploader(_order_book_csv(tmp_path / "alpha.csv")).load(),
            dataset_name="alpha",
        )["plan"]
        plan_b = build_analysis_bundle(
            CSVUploader(
                _order_book_csv(tmp_path / "totally_different_name.csv")
            ).load(),
            dataset_name="totally_different_name",
        )["plan"]

        assert plan_a.dataset_type == plan_b.dataset_type
        assert plan_a.engines == plan_b.engines
        assert plan_a.pre_processing == plan_b.pre_processing

    @pytest.mark.parametrize(
        "filename", ["data.csv", "SOL_1hour.csv", "weird name.JSON.csv"]
    )
    def test_recommended_analyses_ignore_filename(
        self, tmp_path: Path, filename: str
    ) -> None:
        csv_path = _order_book_csv(tmp_path / filename)
        report = CSVUploader(csv_path).validate()
        assert report.dataset_type == "Order Book Data"
        assert "Statistics" in report.recommended_analyses


# ---------------------------------------------------------------------------
# Requirement 15: two CSVs are analysed independently (no leakage)
# ---------------------------------------------------------------------------


class TestDatasetIndependence:
    """Metadata and results from one dataset must never leak into another."""

    def test_different_types_detected(self, tmp_path: Path) -> None:
        ob_report = CSVUploader(_order_book_csv(tmp_path / "ob.csv")).validate()
        ohlcv_report = CSVUploader(_ohlcv_csv(tmp_path / "bars.csv")).validate()

        assert ob_report.dataset_type == "Order Book Data"
        assert ohlcv_report.dataset_type == "OHLCV Market Data"
        assert ob_report.columns != ohlcv_report.columns

    def test_plans_are_independent(self, tmp_path: Path) -> None:
        df_ob = CSVUploader(_order_book_csv(tmp_path / "ob.csv")).load()
        df_ohlcv = CSVUploader(_ohlcv_csv(tmp_path / "bars.csv")).load()

        bundle_ob = build_analysis_bundle(df_ob, dataset_name="ob")
        bundle_ohlcv = build_analysis_bundle(df_ohlcv, dataset_name="bars")

        plan_ob = bundle_ob["plan"]
        plan_ohlcv = bundle_ohlcv["plan"]
        assert plan_ob.dataset_type != plan_ohlcv.dataset_type
        # Each plan's inspection only sees its own dataset's columns.
        ob_cols = set(plan_ob.inspection.numeric_columns)
        ohlcv_cols = set(plan_ohlcv.inspection.numeric_columns)
        assert ob_cols <= {"midpoint", "spread", "buys", "sells"}
        assert ohlcv_cols <= {"open", "high", "low", "close", "volume"}
        assert not ob_cols & ohlcv_cols

    def test_no_metadata_leak_between_uploads(self, tmp_path: Path) -> None:
        up_ob = CSVUploader(_order_book_csv(tmp_path / "ob.csv"))
        up_bars = CSVUploader(_ohlcv_csv(tmp_path / "bars.csv"))

        report_ob = up_ob.validate()
        report_bars = up_bars.validate()

        # Each report reflects only its own file's metadata.
        assert "midpoint" in report_ob.columns
        assert "midpoint" not in report_bars.columns
        assert "close" in report_bars.columns
        assert "close" not in report_ob.columns
        assert report_ob.rows == report_bars.rows == 6

    def test_dataset_manager_instances_do_not_share_state(
        self, tmp_path: Path
    ) -> None:
        raw_a = tmp_path / "a"
        raw_b = tmp_path / "b"
        raw_a.mkdir()
        raw_b.mkdir()
        _order_book_csv(raw_a / "AAA_1min.csv")
        _ohlcv_csv(raw_b / "BBB_5min.csv")

        dm_a = DatasetManager(raw_dir=str(raw_a))
        dm_b = DatasetManager(raw_dir=str(raw_b))

        assert dm_a.list_assets() == ["AAA"]
        assert dm_b.list_assets() == ["BBB"]

        df_a = dm_a.load("AAA", "1min")
        df_b = dm_b.load("BBB", "5min")
        assert "midpoint" in df_a.columns and "midpoint" not in df_b.columns
        assert "close" in df_b.columns and "close" not in df_a.columns


# ---------------------------------------------------------------------------
# Requirement 6: unsupported datasets get a clear explanation
# ---------------------------------------------------------------------------


class TestUnsupportedCsvExplained:
    """A structureless CSV is rejected with an explanatory report."""

    def test_unsupported_csv_report(self, tmp_path: Path) -> None:
        csv_path = _unsupported_csv(tmp_path / "labels.csv")
        report = CSVUploader(csv_path).validate()

        assert report.is_supported is False
        assert report.dataset_type not in ("Order Book Data", "OHLCV Market Data")
        # The explanation says what was detected and why nothing applies.
        assert report.explanation
        assert report.numeric_columns == []
        assert not report.datetime_columns


# ---------------------------------------------------------------------------
# Requirements 1 / 4 / 11: sample dataset + dynamic discovery
# ---------------------------------------------------------------------------


class TestDynamicDiscoveryAndSampleData:
    """DatasetManager discovers whatever is on disk; BTC remains the sample."""

    def test_discovers_arbitrary_assets_and_timeframes(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        raw.mkdir()
        _order_book_csv(raw / "SOL_13min.csv")
        _ohlcv_csv(raw / "DOGE_1day.csv")

        dm = DatasetManager(raw_dir=str(raw))
        assert sorted(dm.list_assets()) == ["DOGE", "SOL"]
        datasets = dm.list_datasets()
        assert ("SOL", "13min") in datasets
        assert ("DOGE", "1day") in datasets

        df_sol = dm.load("SOL", "13min")
        df_doge = dm.load("DOGE", "1day")
        assert len(df_sol) == 6 and len(df_doge) == 6
        # Different assets are independent entries, not aliases.
        assert "midpoint" in df_sol.columns and "close" in df_doge.columns

    @pytest.mark.skipif(
        not os.path.exists(BTC_SAMPLE_PATH), reason="BTC sample dataset not found"
    )
    def test_btc_sample_still_classified_and_planned(self) -> None:
        """Regression guard: the BTC sample dataset keeps working end-to-end."""
        df = pd.read_csv(BTC_SAMPLE_PATH, nrows=200)
        bundle = build_analysis_bundle(df, dataset_name="BTC_1min")

        plan = bundle["plan"]
        assert plan.dataset_type == "Order Book Data"
        assert "Statistics" in plan.engines
        assert plan.capabilities is not None
        assert plan.capabilities.has_order_book is True
