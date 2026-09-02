"""Test suite for the DatasetManager class."""

import os
from pathlib import Path
import sys

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

import pandas as pd
import pytest

from core.dataset_manager import DatasetManager

# ---------------------------------------------------------------------------
# Hermetic fixtures
#
# The DatasetManager tests must NOT depend on the contents of the real
# ``data/raw`` directory: that directory holds large multi-gigabyte files
# that are not part of the repository, and sample files may legitimately
# be added or removed over time.  Instead, every test runs against a
# small closed-world fixture directory that mirrors the documented
# ``{ASSET}_{TIMEFRAME}.csv`` naming convention.
# ---------------------------------------------------------------------------

_ASSETS = ("ADA", "BTC", "ETH")
_TIMEFRAMES = ("1min", "1sec", "5min")
_DATASET_COLUMNS = "system_time,midpoint,spread,buys,sells"

# Twelve rows so tests that request ``nrows=10`` have enough data.
_DATASET_ROWS = "\n".join(
    f"2024-01-01 00:{minute:02d}:00,{40000 + minute},{1.0 + minute / 10},"
    f"{100 + minute},{200 + minute}"
    for minute in range(12)
)


def _write_fixture_dataset(directory: Path, asset: str, timeframe: str) -> None:
    """Write a tiny synthetic dataset following the naming convention."""
    path = directory / f"{asset}_{timeframe}.csv"
    path.write_text(f"{_DATASET_COLUMNS}\n{_DATASET_ROWS}\n", encoding="utf-8")


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """Create a closed-world raw directory with 3 assets x 3 timeframes."""
    for asset in _ASSETS:
        for timeframe in _TIMEFRAMES:
            _write_fixture_dataset(tmp_path, asset, timeframe)
    return tmp_path


@pytest.fixture
def dm(raw_dir: Path) -> DatasetManager:
    """Return a fresh DatasetManager scanning the hermetic fixture."""
    return DatasetManager(raw_dir=raw_dir)


# ---------------------------------------------------------------------------
# Real-sample integration (skipped when the large sample files are absent,
# e.g. on a fresh clone without the bundled multi-GB datasets)
# ---------------------------------------------------------------------------

_REAL_BTC_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "BTC_1min.csv"

requires_real_btc_sample = pytest.mark.skipif(
    not _REAL_BTC_CSV.is_file(),
    reason="real BTC sample dataset (data/raw/BTC_1min.csv) is not present",
)


# ---------------------------------------------------------------------------
# Scanning / discovery
# ---------------------------------------------------------------------------


class TestScanning:
    """Tests for directory scanning and asset/timeframe discovery."""

    def test_list_assets(self, dm: DatasetManager) -> None:
        """list_assets should return all three assets sorted."""
        assert dm.list_assets() == ["ADA", "BTC", "ETH"]

    def test_list_timeframes(self, dm: DatasetManager) -> None:
        """list_timeframes should return all three timeframes for each asset."""
        for asset in dm.list_assets():
            assert dm.list_timeframes(asset) == ["1min", "1sec", "5min"]

    def test_list_timeframes_unknown_asset(self, dm: DatasetManager) -> None:
        """list_timeframes should raise ValueError for unknown asset."""
        with pytest.raises(ValueError, match="Asset 'XYZ' not found"):
            dm.list_timeframes("XYZ")

    def test_list_datasets(self, dm: DatasetManager) -> None:
        """list_datasets should return all 9 (asset, timeframe) pairs."""
        datasets = dm.list_datasets()
        assert len(datasets) == 9
        assert ("BTC", "1min") in datasets
        assert ("ADA", "1sec") in datasets
        assert ("ETH", "5min") in datasets

    def test_nonexistent_directory(self) -> None:
        """A non-existent directory should yield an empty index."""
        dm = DatasetManager(raw_dir="/nonexistent/path")
        assert dm.list_assets() == []
        assert dm.list_datasets() == []

    def test_refresh(self, dm: DatasetManager) -> None:
        """refresh should re-scan without clearing the cache."""
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1
        dm.refresh()
        assert dm.cache_info()["cached_datasets"] == 1
        assert dm.list_assets() == ["ADA", "BTC", "ETH"]


# ---------------------------------------------------------------------------
# Loading / caching
# ---------------------------------------------------------------------------


class TestLoading:
    """Tests for the load method and caching behavior."""

    def test_load_returns_dataframe(self, dm: DatasetManager) -> None:
        """load should return a pandas DataFrame with expected columns."""
        df = dm.load("BTC", "1min")
        assert isinstance(df, pd.DataFrame)
        assert "system_time" in df.columns
        assert "midpoint" in df.columns
        assert "spread" in df.columns
        assert "buys" in df.columns
        assert "sells" in df.columns

    def test_load_caches(self, dm: DatasetManager) -> None:
        """load should cache the dataset after first read."""
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1

    def test_load_returns_copy_by_default(self, dm: DatasetManager) -> None:
        """load should return a copy so the cache is not mutated."""
        df1 = dm.load("BTC", "1min")
        df2 = dm.load("BTC", "1min")
        assert df1 is not df2

    def test_load_copy_false_returns_cached(self, dm: DatasetManager) -> None:
        """load with copy=False should return the cached object."""
        df1 = dm.load("BTC", "1min", copy=False)
        df2 = dm.load("BTC", "1min", copy=False)
        assert df1 is df2

    def test_load_unknown_asset(self, dm: DatasetManager) -> None:
        """load should raise ValueError for an unknown asset."""
        with pytest.raises(ValueError, match="Asset 'XYZ' not found"):
            dm.load("XYZ", "1min")

    def test_load_unknown_timeframe(self, dm: DatasetManager) -> None:
        """load should raise ValueError for an unknown timeframe."""
        with pytest.raises(ValueError, match="Timeframe '1hour' not available"):
            dm.load("BTC", "1hour")

    def test_load_all_datasets(self, dm: DatasetManager) -> None:
        """Every discovered dataset should load successfully."""
        for asset, tf in dm.list_datasets():
            df = dm.load(asset, tf)
            assert not df.empty
        assert dm.cache_info()["cached_datasets"] == 9


# ---------------------------------------------------------------------------
# Column validation
# ---------------------------------------------------------------------------


class TestValidation:
    """Tests for required-column validation."""

    def test_missing_required_columns(self, dm: DatasetManager) -> None:
        """A dataset missing required columns should raise ValueError."""
        dm_required = DatasetManager(
            raw_dir=dm.raw_dir, required_columns={"nonexistent_column"}
        )
        with pytest.raises(ValueError, match="missing required columns"):
            dm_required.load("BTC", "1min")

    def test_custom_required_columns(self, dm: DatasetManager) -> None:
        """Custom required columns that exist should load fine."""
        dm_custom = DatasetManager(
            raw_dir=dm.raw_dir,
            required_columns={"system_time", "midpoint", "spread"},
        )
        df = dm_custom.load("BTC", "1min")
        assert "midpoint" in df.columns


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------


class TestCache:
    """Tests for cache management utilities."""

    def test_clear_cache(self, dm: DatasetManager) -> None:
        """clear_cache should empty the cache."""
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1
        dm.clear_cache()
        assert dm.cache_info()["cached_datasets"] == 0

    def test_cache_info(self, dm: DatasetManager) -> None:
        """cache_info should report correct counts."""
        info = dm.cache_info()
        assert info["total_assets"] == 3
        assert info["total_datasets"] == 9
        assert info["cached_datasets"] == 0

    def test_repr(self, dm: DatasetManager) -> None:
        """__repr__ should include key information."""
        repr_str = repr(dm)
        assert "DatasetManager" in repr_str
        assert "raw_dir" in repr_str


# ---------------------------------------------------------------------------
# Date parsing
# ---------------------------------------------------------------------------


class TestDateParsing:
    """Tests for the parse_dates option."""

    def test_system_time_parsed(self, dm: DatasetManager) -> None:
        """system_time should be parsed as datetime by default."""
        df = dm.load("BTC", "1min")
        assert pd.api.types.is_datetime64_any_dtype(df["system_time"])

    def test_system_time_not_parsed(self, raw_dir: Path) -> None:
        """With parse_dates=False, system_time should remain a string."""
        dm = DatasetManager(raw_dir=raw_dir, parse_dates=False)
        df = dm.load("BTC", "1min")
        assert not pd.api.types.is_datetime64_any_dtype(df["system_time"])


class TestRealSampleIntegration:
    """Integration test against the real bundled BTC sample dataset.

    Skipped automatically on clones that do not include the large
    multi-gigabyte sample files in ``data/raw/``.
    """

    @requires_real_btc_sample
    def test_real_btc_sample_loads(self) -> None:
        """The real BTC_1min sample should discover and load cleanly."""
        dm = DatasetManager()
        assert "BTC" in dm.list_assets()
        assert "1min" in dm.list_timeframes("BTC")
        df = dm.load("BTC", "1min")
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "system_time" in df.columns
        assert "midpoint" in df.columns


# ---------------------------------------------------------------------------
# load_file
# ---------------------------------------------------------------------------


class TestLoadFile:
    """Tests for the generic ``load_file`` method."""

    def test_load_file_returns_dataframe(self, dm: DatasetManager) -> None:
        """load_file should return a pandas DataFrame with expected columns."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df = dm.load_file(filepath)
        assert isinstance(df, pd.DataFrame)
        assert "system_time" in df.columns
        assert "midpoint" in df.columns
        assert "spread" in df.columns
        assert "buys" in df.columns
        assert "sells" in df.columns

    def test_load_file_caches(self, dm: DatasetManager) -> None:
        """load_file should cache the dataset after first read."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        dm.load_file(filepath)
        assert dm.cache_info()["cached_datasets"] == 1

    def test_load_file_returns_copy_by_default(self, dm: DatasetManager) -> None:
        """load_file should return a copy so the cache is not mutated."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df1 = dm.load_file(filepath)
        df2 = dm.load_file(filepath)
        assert df1 is not df2

    def test_load_file_copy_false_returns_cached(self, dm: DatasetManager) -> None:
        """load_file with copy=False should return the cached object."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df1 = dm.load_file(filepath, copy=False)
        df2 = dm.load_file(filepath, copy=False)
        assert df1 is df2

    def test_load_file_not_found(self, dm: DatasetManager) -> None:
        """load_file should raise FileNotFoundError for a missing file."""
        with pytest.raises(FileNotFoundError, match="Data file not found"):
            dm.load_file("/nonexistent/path/file.csv")

    def test_load_file_missing_required_columns(self, dm: DatasetManager) -> None:
        """load_file should raise ValueError for missing required columns."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        with pytest.raises(ValueError, match="missing required columns"):
            dm.load_file(filepath, required_columns={"nonexistent_column"})

    def test_load_file_custom_required_columns(self, dm: DatasetManager) -> None:
        """Custom required columns that exist should load fine."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df = dm.load_file(filepath, required_columns={"system_time", "midpoint", "spread"})
        assert "midpoint" in df.columns

    def test_load_file_system_time_parsed(self, dm: DatasetManager) -> None:
        """system_time should be parsed as datetime by default."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df = dm.load_file(filepath)
        assert pd.api.types.is_datetime64_any_dtype(df["system_time"])

    def test_load_file_system_time_not_parsed(self, dm: DatasetManager) -> None:
        """With parse_dates=False, system_time should remain a string."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df = dm.load_file(filepath, parse_dates=False)
        assert not pd.api.types.is_datetime64_any_dtype(df["system_time"])

    def test_load_file_with_nrows(self, dm: DatasetManager) -> None:
        """load_file should support nrows kwarg and not cache partial reads."""
        filepath = dm.raw_dir / "BTC_1min.csv"
        df = dm.load_file(filepath, nrows=10)
        assert len(df) == 10
        # Partial reads should not be cached
        assert dm.cache_info()["cached_datasets"] == 0

    def test_load_file_accepts_string_path(self, dm: DatasetManager) -> None:
        """load_file should accept a string path, not just Path objects."""
        filepath = str(dm.raw_dir / "BTC_1min.csv")
        df = dm.load_file(filepath)
        assert isinstance(df, pd.DataFrame)
        assert "midpoint" in df.columns

    def test_load_file_shares_cache_with_load(self, dm: DatasetManager) -> None:
        """load_file and load should share the same cache entry."""
        # Load via load() first
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1
        # Load the same file via load_file() — should hit the cache
        filepath = dm.raw_dir / "BTC_1min.csv"
        dm.load_file(filepath)
        assert dm.cache_info()["cached_datasets"] == 1

    def test_load_file_processed_data(self) -> None:
        """load_file should be able to load processed data files."""
        project_root = Path(__file__).resolve().parents[1]
        processed_path = project_root / "data" / "processed" / "BTC_1min_clean.csv"
        if not processed_path.is_file():
            pytest.skip("Processed data file not found")
        dm = DatasetManager()
        df = dm.load_file(processed_path)
        assert isinstance(df, pd.DataFrame)
        assert "midpoint" in df.columns


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases: malformed filenames, empty datasets,
    corrupted CSV files, and datasets with extra columns."""

    # -- Malformed filenames ------------------------------------------------

    def test_malformed_filename_skipped(self, tmp_path) -> None:
        """Files not matching {ASSET}_{TIMEFRAME}.csv should be skipped."""
        # Create a file with a malformed name (no underscore separator)
        bad_file = tmp_path / "README.csv"
        bad_file.write_text("system_time,midpoint,spread,buys,sells\n")
        # Create a valid file
        good_file = tmp_path / "BTC_1min.csv"
        good_file.write_text(
            "system_time,midpoint,spread,buys,sells\n2024-01-01,40000,1.0,100,200\n"
        )
        dm = DatasetManager(raw_dir=tmp_path)
        # The malformed file should not appear in the index
        assert dm.list_assets() == ["BTC"]
        assert dm.list_timeframes("BTC") == ["1min"]

    def test_malformed_filename_no_extension(self, tmp_path) -> None:
        """Files without .csv extension should be skipped."""
        bad_file = tmp_path / "BTC_1min.txt"
        bad_file.write_text("system_time,midpoint,spread,buys,sells\n")
        good_file = tmp_path / "BTC_1min.csv"
        good_file.write_text(
            "system_time,midpoint,spread,buys,sells\n2024-01-01,40000,1.0,100,200\n"
        )
        dm = DatasetManager(raw_dir=tmp_path)
        assert dm.list_assets() == ["BTC"]

    def test_malformed_filename_double_extension(self, tmp_path) -> None:
        """Files with .csv.csv extension should be parsed correctly."""
        # The pattern is ^(.+)_(.+)\.csv$ — "BTC_1min.csv.csv" would
        # match with asset="BTC" and timeframe="1min.csv"
        file = tmp_path / "BTC_1min.csv.csv"
        file.write_text("system_time,midpoint,spread,buys,sells\n2024-01-01,40000,1.0,100,200\n")
        dm = DatasetManager(raw_dir=tmp_path)
        # The file matches the pattern, so it should be indexed
        assert "BTC" in dm.list_assets()

    # -- Empty datasets ----------------------------------------------------

    def test_empty_csv_header_only(self, tmp_path) -> None:
        """A CSV with only headers (no data rows) should load as empty."""
        filepath = tmp_path / "BTC_1min.csv"
        filepath.write_text("system_time,midpoint,spread,buys,sells\n")
        dm = DatasetManager(raw_dir=tmp_path)
        df = dm.load("BTC", "1min")
        assert df.empty
        assert list(df.columns) == ["system_time", "midpoint", "spread", "buys", "sells"]

    def test_empty_csv_no_columns(self, tmp_path) -> None:
        """A completely empty CSV file should raise an error on load."""
        filepath = tmp_path / "BTC_1min.csv"
        filepath.write_text("")
        dm = DatasetManager(raw_dir=tmp_path)
        # The file matches the naming pattern, so it's indexed
        assert "BTC" in dm.list_assets()
        # But loading it should fail — pandas raises EmptyDataError which
        # DatasetManager wraps as IOError
        with pytest.raises((IOError, ValueError)):
            dm.load("BTC", "1min")

    # -- Corrupted CSV files ------------------------------------------------

    def test_corrupted_csv_raises_ioerror(self, tmp_path) -> None:
        """A corrupted CSV file should raise IOError."""
        filepath = tmp_path / "BTC_1min.csv"
        # Write binary garbage that is not valid CSV
        filepath.write_bytes(b"\x00\x01\x02\x03\xff\xfe")
        dm = DatasetManager(raw_dir=tmp_path)
        with pytest.raises((IOError, ValueError)):
            dm.load("BTC", "1min")

    def test_corrupted_csv_partial_data(self, tmp_path) -> None:
        """A CSV with inconsistent column counts should still load."""
        filepath = tmp_path / "BTC_1min.csv"
        filepath.write_text(
            "system_time,midpoint,spread,buys,sells\n"
            "2024-01-01,40000,1.0,100,200\n"
            "2024-01-02,41000,1.5,150\n"  # missing 'sells' value
        )
        dm = DatasetManager(raw_dir=tmp_path)
        df = dm.load("BTC", "1min")
        assert len(df) == 2
        assert "midpoint" in df.columns

    # -- Datasets with extra columns ---------------------------------------

    def test_dataset_with_extra_columns(self, tmp_path) -> None:
        """A dataset with extra columns beyond the required ones should load."""
        filepath = tmp_path / "BTC_1min.csv"
        filepath.write_text(
            "system_time,midpoint,spread,buys,sells,extra_col,another_col\n"
            "2024-01-01,40000,1.0,100,200,foo,bar\n"
            "2024-01-02,41000,1.5,150,250,baz,qux\n"
        )
        dm = DatasetManager(raw_dir=tmp_path)
        df = dm.load("BTC", "1min")
        assert "extra_col" in df.columns
        assert "another_col" in df.columns
        assert "midpoint" in df.columns
        assert len(df) == 2

    def test_load_file_with_extra_columns(self, tmp_path) -> None:
        """load_file should also handle extra columns gracefully."""
        filepath = tmp_path / "custom_data.csv"
        filepath.write_text(
            "system_time,midpoint,spread,buys,sells,extra_col\n2024-01-01,40000,1.0,100,200,foo\n"
        )
        dm = DatasetManager(raw_dir=tmp_path)
        df = dm.load_file(filepath)
        assert "extra_col" in df.columns
        assert "midpoint" in df.columns

    # -- Caching behavior --------------------------------------------------

    def test_cache_returns_same_data(self, dm: DatasetManager) -> None:
        """Cached data should be identical (by value) across calls."""
        df1 = dm.load("BTC", "1min")
        df2 = dm.load("BTC", "1min")
        pd.testing.assert_frame_equal(df1, df2)

    def test_cache_persists_across_methods(self, dm: DatasetManager) -> None:
        """Loading via load() then load_file() should use the cache."""
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1
        filepath = dm.raw_dir / "BTC_1min.csv"
        df = dm.load_file(filepath)
        # Cache count should not increase
        assert dm.cache_info()["cached_datasets"] == 1
        assert "midpoint" in df.columns

    def test_clear_cache_forces_reload(self, dm: DatasetManager) -> None:
        """After clear_cache, load should re-read from disk."""
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1
        dm.clear_cache()
        assert dm.cache_info()["cached_datasets"] == 0
        dm.load("BTC", "1min")
        assert dm.cache_info()["cached_datasets"] == 1

    def test_multiple_assets_cached_independently(self, dm: DatasetManager) -> None:
        """Loading different assets should create separate cache entries."""
        dm.load("BTC", "1min")
        dm.load("ETH", "1min")
        dm.load("ADA", "1min")
        assert dm.cache_info()["cached_datasets"] == 3

    # -- load_file with various kwargs -------------------------------------

    def test_load_file_with_usecols(self, tmp_path) -> None:
        """load_file should support usecols kwarg."""
        filepath = tmp_path / "BTC_1min.csv"
        filepath.write_text(
            "system_time,midpoint,spread,buys,sells,extra_col\n"
            "2024-01-01,40000,1.0,100,200,foo\n"
            "2024-01-02,41000,1.5,150,250,baz\n"
        )
        dm = DatasetManager(raw_dir=tmp_path)
        df = dm.load_file(
            filepath,
            usecols=["system_time", "midpoint", "spread", "buys", "sells"],
        )
        assert "extra_col" not in df.columns
        assert "midpoint" in df.columns

    def test_load_file_with_dtype(self, tmp_path) -> None:
        """load_file should support dtype kwarg."""
        filepath = tmp_path / "BTC_1min.csv"
        filepath.write_text(
            "system_time,midpoint,spread,buys,sells\n2024-01-01,40000,1.0,100,200\n"
        )
        dm = DatasetManager(raw_dir=tmp_path)
        df = dm.load_file(filepath, dtype={"midpoint": float})
        assert df["midpoint"].dtype == float
