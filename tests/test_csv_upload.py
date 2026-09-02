"""Tests for the user-facing CSV upload system (``src/upload.py``).

These tests exercise both the validation layer (``CSVUploader.validate`` /
``UploadReport``) and the integration with QuantLab's existing analysis
pipeline (``build_analysis_bundle``), proving that an *uploaded* CSV is
analysed exactly like any local dataset.
"""

import json
import os
from pathlib import Path
import warnings

import pandas as pd
import pytest

from core.pipeline import build_analysis_bundle
from upload import CSVUploader

# ---------------------------------------------------------------------------
# Repository-root-anchored path to the real BTC dataset (integration tests).
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "BTC_1min.csv")


# ---------------------------------------------------------------------------
# Shared CSV fixtures
# ---------------------------------------------------------------------------
ORDER_BOOK_HEADER = "system_time,midpoint,spread,buys,sells\n"
ORDER_BOOK_ROW = "{ts},{mid},{spr},{buys},{sells}\n"


def _order_book_csv(path: Path, n: int = 5) -> Path:
    """Write a minimal, valid order-book CSV and return its path."""
    lines = [ORDER_BOOK_HEADER]
    for i in range(n):
        lines.append(
            ORDER_BOOK_ROW.format(
                ts=f"2024-01-{i + 1:02d}",
                mid=40000 + i,
                spr=0.1 * (i + 1),
                buys=100 + i,
                sells=200 + i,
            )
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Valid uploads
# ---------------------------------------------------------------------------


class TestValidUpload:
    """An analytically useful CSV should validate and be marked supported."""

    def test_order_book_csv_is_supported(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=5)

        uploader = CSVUploader(csv_path)
        report = uploader.validate()

        assert report.is_supported is True
        assert report.has_errors is False
        assert report.dataset_type == "Order Book Data"
        assert report.confidence > 0.5
        assert report.rows == 5
        assert report.n_columns == 5
        assert report.columns == ["system_time", "midpoint", "spread", "buys", "sells"]
        assert report.missing_values == {}
        assert report.duplicate_rows == 0
        assert "system_time" in report.datetime_columns
        assert report.numeric_columns == ["midpoint", "spread", "buys", "sells"]
        assert "Statistics" in report.recommended_analyses
        assert "Risk" in report.recommended_analyses

    def test_filename_and_dataset_name_defaults(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "my_data.csv", n=3)

        uploader = CSVUploader(csv_path)

        assert uploader.filename == "my_data.csv"
        assert uploader.dataset_name == "my_data"
        assert uploader.is_csv is True

    def test_explicit_dataset_name(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "x.csv", n=2)

        uploader = CSVUploader(csv_path, dataset_name="custom_name")

        assert uploader.dataset_name == "custom_name"
        assert uploader.validate().rows == 2

    def test_ohlcv_csv_classified(self, tmp_path: Path) -> None:
        csv_path = _write(
            tmp_path / "ohlcv.csv",
            "timestamp,open,high,low,close,volume\n"
            "2024-01-01,100,101,99,100,500\n"
            "2024-01-02,101,102,100,101,510\n"
            "2024-01-03,102,103,101,102,520\n",
        )

        report = CSVUploader(csv_path).validate()

        assert report.is_supported is True
        assert report.dataset_type == "OHLCV Market Data"
        assert set(report.numeric_columns) == {"open", "high", "low", "close", "volume"}
        assert "Statistics" in report.recommended_analyses

    def test_load_returns_in_memory_dataframe(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=4)

        uploader = CSVUploader(csv_path)
        df = uploader.load()

        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == 4
        assert df.shape[1] == 5
        # The DataFrame cached on the report is the same object returned by load().
        assert uploader.report.dataframe is df


# ---------------------------------------------------------------------------
# Edge cases / error handling
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Degenerate inputs must never raise; they surface as validation issues."""

    def test_truly_empty_file(self, tmp_path: Path) -> None:
        csv_path = _write(tmp_path / "empty.csv", "")

        report = CSVUploader(csv_path).validate()

        assert report.is_supported is False
        assert report.has_errors is True
        assert report.rows == 0
        assert report.dataset_type == "Unknown"
        assert any(i.severity == "error" and i.category == "empty_dataset" for i in report.issues)

    def test_header_only_file(self, tmp_path: Path) -> None:
        csv_path = _write(tmp_path / "header.csv", ORDER_BOOK_HEADER)

        report = CSVUploader(csv_path).validate()

        assert report.is_supported is False
        assert report.rows == 0

    def test_malformed_ragged_rows(self, tmp_path: Path) -> None:
        csv_path = _write(tmp_path / "bad.csv", "a,b\n1,2\n3,4,5\n")

        report = CSVUploader(csv_path).validate()

        assert report.is_supported is False
        assert report.has_errors is True
        assert any(i.category == "readability" for i in report.issues)

    def test_non_csv_extension_rejected(self, tmp_path: Path) -> None:
        txt_path = _write(tmp_path / "notes.txt", "a,b\n1,2\n")

        uploader = CSVUploader(txt_path)

        assert uploader.is_csv is False
        report = uploader.validate()

        assert report.is_supported is False
        assert report.has_errors is True
        assert any(i.severity == "error" and i.category == "file_extension" for i in report.issues)

    def test_missing_file_rejected(self, tmp_path: Path) -> None:
        uploader = CSVUploader(tmp_path / "does_not_exist.csv")

        report = uploader.validate()

        assert report.is_supported is False
        assert report.has_errors is True
        assert any(i.category == "readability" for i in report.issues)

    def test_load_raises_for_unsupported(self, tmp_path: Path) -> None:
        csv_path = _write(tmp_path / "empty.csv", "")

        uploader = CSVUploader(csv_path)

        with pytest.raises(ValueError):
            uploader.load()


# ---------------------------------------------------------------------------
# Data-quality handling
# ---------------------------------------------------------------------------


class TestDataQuality:
    """Missing values, extra columns, and invalid timestamps are tolerated."""

    def test_missing_values_recorded_and_supported(self, tmp_path: Path) -> None:
        csv_path = _write(
            tmp_path / "missing.csv",
            "system_time,midpoint,spread,buys,sells\n"
            "2024-01-01,40000,1.0,100,200\n"
            "2024-01-02,,2.0,,200\n"
            "2024-01-03,40002,3.0,130,\n",
        )

        report = CSVUploader(csv_path).validate()

        assert report.is_supported is True
        assert report.missing_values == {"midpoint": 1, "buys": 1, "sells": 1}
        assert any(
            i.severity == "warning" and i.category == "missing_values" for i in report.issues
        )
        # Missing values trigger a Data-Cleaning pre-processing step.
        assert "Data Cleaning" in report.pre_processing

    def test_extra_columns_treated_as_categorical(self, tmp_path: Path) -> None:
        csv_path = _write(
            tmp_path / "extra.csv",
            "system_time,midpoint,spread,buys,sells,extra_col,another_col\n"
            "2024-01-01,40000,0.1,100,200,x0,y0\n"
            "2024-01-02,40001,0.2,101,201,x1,y1\n"
            "2024-01-03,40002,0.3,102,202,x2,y2\n"
            "2024-01-04,40003,0.4,103,203,x3,y3\n"
            "2024-01-05,40004,0.5,104,204,x4,y4\n",
        )

        report = CSVUploader(csv_path).validate()

        assert report.is_supported is True
        assert report.n_columns == 7
        assert set(report.categorical_columns) >= {"extra_col", "another_col"}
        assert "Statistics" in report.recommended_analyses

    def test_invalid_timestamps_flagged(self, tmp_path: Path) -> None:
        csv_path = _write(
            tmp_path / "badts.csv",
            "system_time,price\nNOTADATE,100\n2024-01-02,101\nBAD,102\n",
        )

        with warnings.catch_warnings():
            # pandas falls back to dateutil when it cannot infer a format.
            warnings.simplefilter("ignore", UserWarning)
            report = CSVUploader(csv_path).validate()

        assert report.is_supported is True
        assert report.invalid_values.get("system_time", 0) >= 1
        assert report.missing_values.get("system_time", 0) >= 1
        assert any(
            i.severity == "warning" and i.category == "invalid_values" for i in report.issues
        )

    def test_duplicate_rows_counted(self, tmp_path: Path) -> None:
        csv_path = _write(
            tmp_path / "dup.csv",
            ORDER_BOOK_HEADER + "2024-01-01,40000,0.1,100,200\n" + "2024-01-01,40000,0.1,100,200\n",
        )

        report = CSVUploader(csv_path).validate()

        assert report.rows == 2
        # Two identical rows => one duplicate.
        assert report.duplicate_rows >= 1
        assert any(
            i.severity == "warning" and i.category == "duplicate_rows" for i in report.issues
        )


# ---------------------------------------------------------------------------
# Security: uploaded files never touch the repository
# ---------------------------------------------------------------------------


class TestSecurity:
    """An upload must not copy/write the dataset into the repository."""

    def test_upload_does_not_write_into_repo(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "incoming.csv", n=3)

        uploader = CSVUploader(csv_path)
        uploader.validate()
        uploader.load()

        # No copy of the file should land in the project's data dirs.
        repo_data = Path(DATA_PATH).resolve().parent.parent / "data"
        assert not (repo_data / "incoming.csv").exists()
        assert not (repo_data / "processed" / "incoming.csv").exists()

    def test_to_dict_is_json_serializable(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=3)

        report = CSVUploader(csv_path).validate()
        payload = report.to_dict()

        # The live DataFrame is intentionally excluded from the payload.
        assert "dataframe" not in payload
        assert payload["dataset_type"] == "Order Book Data"
        # json.dumps must succeed (no embedded pandas objects).
        json.dumps(payload)


# ---------------------------------------------------------------------------
# Integration: uploaded CSV feeds the existing analysis pipeline
# ---------------------------------------------------------------------------


class TestPipelineIntegration:
    """An uploaded CSV must produce the same bundle as a local dataset."""

    def test_upload_report_matches_pipeline_bundle(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=5)

        uploader = CSVUploader(csv_path)
        report = uploader.validate()
        df = uploader.load()

        bundle = build_analysis_bundle(df, dataset_name=report.dataset_name)

        # The uploader's classification is identical to the pipeline's.
        assert bundle["classification"].dataset_type == report.dataset_type
        assert bundle["classification"].confidence == pytest.approx(report.confidence)
        # The recommended analyses are exactly the engines the planner produces.
        assert list(bundle["plan"].engines) == report.recommended_analyses
        # Numeric columns discovered by the uploader match the inspector's.
        assert set(bundle["inspection"].numeric_columns) == set(report.numeric_columns)

    @pytest.mark.skipif(not os.path.exists(DATA_PATH), reason="Real BTC data file not found")
    def test_real_btc_upload_through_pipeline(self) -> None:
        uploader = CSVUploader(DATA_PATH)
        report = uploader.validate()

        assert report.is_supported is True
        assert report.dataset_type == "Order Book Data"
        assert report.confidence == pytest.approx(1.0)
        assert report.rows > 0
        assert report.recommended_analyses  # non-empty plan

        df = uploader.load()
        bundle = build_analysis_bundle(df, dataset_name=report.dataset_name)

        assert bundle["classification"].dataset_type == report.dataset_type
        assert report.confidence == pytest.approx(bundle["classification"].confidence)
        assert "midpoint" in bundle["inspection"].numeric_columns


# ---------------------------------------------------------------------------
# Filename management
# ---------------------------------------------------------------------------


class TestFilenameManagement:
    """Tests for set_filename on both CSVUploader and UploadReport."""

    def test_uploader_set_filename(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "original.csv", n=3)
        uploader = CSVUploader(csv_path)
        uploader.set_filename("renamed_data.csv")

        assert uploader.filename == "renamed_data.csv"
        assert uploader.dataset_name == "renamed_data"

    def test_uploader_set_filename_adds_extension(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "original.csv", n=3)
        uploader = CSVUploader(csv_path)
        uploader.set_filename("my_report")

        assert uploader.filename == "my_report.csv"

    def test_uploader_set_filename_preserves_explicit_name(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=3)
        uploader = CSVUploader(csv_path, dataset_name="explicit_name")
        uploader.set_filename("new_name.csv")

        assert uploader.filename == "new_name.csv"
        assert uploader.dataset_name == "explicit_name"

    def test_report_set_filename(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "orig.csv", n=3)
        report = CSVUploader(csv_path).validate()
        report.set_filename("renamed.csv")

        assert report.filename == "renamed.csv"
        assert report.dataset_name == "renamed"


# ---------------------------------------------------------------------------
# File-size enforcement
# ---------------------------------------------------------------------------


class TestFileSize:
    """Tests for the max_file_size parameter."""

    def test_file_too_large_rejected(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "large.csv", n=3)
        uploader = CSVUploader(csv_path, max_file_size=1)

        report = uploader.validate()
        assert report.is_supported is False
        assert report.has_errors is True
        assert any(i.severity == "error" and i.category == "file_size" for i in report.issues)
        assert report.file_size_bytes >= 1
        assert "file_size_bytes" in report.to_dict()

        # The file-size issue should carry structured details.
        size_issue = next(i for i in report.issues if i.category == "file_size")
        assert size_issue.details["file_size_bytes"] == report.file_size_bytes
        assert size_issue.details["max_size_bytes"] == 1

    def test_file_within_size_accepted(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "small.csv", n=3)
        uploader = CSVUploader(csv_path, max_file_size=10 * 1024 * 1024)

        report = uploader.validate()
        assert report.is_supported is True
        assert report.file_size_bytes > 0
        assert report.file_size_human != "0 B"


# ---------------------------------------------------------------------------
# Column name normalization
# ---------------------------------------------------------------------------


class TestColumnNormalization:
    """Tests for the _COLUMN_NAME_ALIASES mapping via CSVUploader.validate."""

    def test_ohlcv_aliases_normalized(self, tmp_path: Path) -> None:
        """Common OHLCV column-name variants should be normalized to canonical names."""
        csv_path = _write(
            tmp_path / "aliases.csv",
            "timestamp,opening_price,high_price,low_price,closing_price,volume\n"
            "2024-01-01,100,101,99,100,500\n"
            "2024-01-02,101,102,100,101,510\n"
            "2024-01-03,102,103,101,102,520\n",
        )

        report = CSVUploader(csv_path).validate()
        assert report.is_supported is True
        assert report.dataset_type == "OHLCV Market Data"
        assert set(report.numeric_columns) == {"open", "high", "low", "close", "volume"}

    def test_order_book_aliases_normalized(self, tmp_path: Path) -> None:
        """Common order-book column variants should be normalized to canonical names."""
        csv_path = _write(
            tmp_path / "ob_aliases.csv",
            "system_time,midpoint,bidask_spread,bid_size,ask_size\n"
            "2024-01-01,40000,1.0,100,200\n"
            "2024-01-02,40001,1.1,101,201\n"
            "2024-01-03,40002,1.2,102,202\n",
        )

        report = CSVUploader(csv_path).validate()
        assert report.is_supported is True
        assert report.dataset_type == "Order Book Data"
        assert "midpoint" in report.numeric_columns
        assert "spread" in report.numeric_columns
        assert "buys" in report.numeric_columns
        assert "sells" in report.numeric_columns


# ---------------------------------------------------------------------------
# Upload metadata
# ---------------------------------------------------------------------------


class TestUploadMetadata:
    """Tests for the new upload-metadata fields on UploadReport."""

    def test_upload_metadata_populated(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=5)
        report = CSVUploader(csv_path).validate()

        assert report.file_size_bytes > 0
        assert report.file_size_human != "0 B"
        assert report.upload_timestamp != ""
        assert report.processing_time_seconds >= 0.0

    def test_upload_metadata_in_to_dict(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=3)
        report = CSVUploader(csv_path).validate()
        payload = report.to_dict()

        assert "file_size_bytes" in payload
        assert "file_size_human" in payload
        assert "upload_timestamp" in payload
        assert "processing_time_seconds" in payload
        assert payload["file_size_bytes"] > 0
        json.dumps(payload)

    def test_empty_report_metadata(self, tmp_path: Path) -> None:
        """Files that fail validation still carry metadata in the report."""
        uploader = CSVUploader(tmp_path / "does_not_exist.csv")
        report = uploader.validate()

        assert report.is_supported is False
        assert report.file_size_bytes == 0
        assert report.file_size_human == "0 B"
        assert report.upload_timestamp != ""

    def test_validation_issue_has_details(self, tmp_path: Path) -> None:
        csv_path = _order_book_csv(tmp_path / "data.csv", n=3)
        report = CSVUploader(csv_path).validate()

        for issue in report.issues:
            assert hasattr(issue, "details")
            assert isinstance(issue.details, dict)
