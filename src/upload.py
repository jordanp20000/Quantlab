"""User-facing CSV upload system for QuantLab.

Provides :class:`CSVUploader`, a validation + in-memory loading utility that
lets users upload an *arbitrary* CSV file (any filename, any location) and
feed it into QuantLab's **existing** analysis pipeline:

    User CSV Upload -> DataFrame -> DataInspector -> DatasetClassifier
                    -> AnalysisPlanner -> analysis engines -> Research Engine
                    -> Dashboard / Reports / Exports

The uploader does **not** create a separate pipeline.  It reuses the same
:class:`~core.data_inspector.DataInspector`,
:class:`~core.dataset_classifier.DatasetClassifier`, and
:class:`~core.analysis_planner.AnalysisPlanner` used by the local-dataset
workflow, so an uploaded CSV is analyzed exactly like any other dataset.

Security
--------
Uploaded files are treated strictly as data:

* Only the ``.csv`` extension is accepted.
* Files are read once into memory and never written back to the repository
  or used to derive application paths.
* The user-supplied filename is used for display only; it never overrides
  internal application or repository paths.
* No uploaded content is ever executed.

Typical usage::

    from upload import CSVUploader

    uploader = CSVUploader("/path/to/my_data.csv")
    report = uploader.validate()
    print(report.dataset_type, report.confidence)
    df = uploader.load()          # in-memory DataFrame
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd
import pandera.pandas as pa

from core.analysis_planner import AnalysisPlanner
from core.data_inspector import DataInspector, to_datetime_lenient
from core.dataset_classifier import DatasetClassifier
from pandas_utils import as_series

logger = logging.getLogger(__name__)


def _build_pandera_schema(df: pd.DataFrame, dataset_type: str) -> pa.DataFrameSchema | None:
    """Create a flexible Pandera schema for the detected dataset type.

    The goal is to validate the most important structural assumptions without
    imposing strict, dataset-wide rules on every CSV upload. QuantLab already
    handles missing values, invalid timestamps, and dataset-specific quality
    heuristics, so the Pandera layer should be a light safety net rather than a
    second classification engine.
    """
    data_columns = {str(c) for c in df.columns}

    if dataset_type == "OHLCV Market Data":
        required: dict[str, pa.Column] = {
            col: pa.Column(float, nullable=True, coerce=True)
            for col in ("open", "high", "low", "close")
            if col in data_columns
        }
        if "volume" in data_columns:
            required["volume"] = pa.Column(float, nullable=True, coerce=True)
        if not required:
            return None
        return pa.DataFrameSchema(required, strict=False)

    if dataset_type == "Order Book Data":
        required = {
            col: pa.Column(float, nullable=True, coerce=True)
            for col in ("midpoint", "spread", "buys", "sells")
            if col in data_columns
        }
        if not required:
            return None
        return pa.DataFrameSchema(required, strict=False)

    numeric_columns = [str(c) for c in df.select_dtypes(include="number").columns]
    if numeric_columns and dataset_type != "Unknown":
        return pa.DataFrameSchema(
            {col: pa.Column(float, nullable=True, coerce=True) for col in numeric_columns},
            strict=False,
        )

    return None


def _apply_pandera_validation(
    df: pd.DataFrame,
    dataset_type: str,
    issues: list[ValidationIssue],
) -> None:
    """Apply Pandera validation when it meaningfully improves input safety."""
    schema = _build_pandera_schema(df, dataset_type)
    if schema is None:
        return

    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaError as exc:
        issues.append(
            ValidationIssue(
                "warning",
                "pandera_validation",
                "The dataset passed the file-level checks but failed Pandera structural validation. Please review column types and logical constraints.",
                details={"dataset_type": dataset_type, "error": str(exc)},
            )
        )
    except Exception as exc:  # pragma: no cover - defensive catch for library edge cases
        issues.append(
            ValidationIssue(
                "error",
                "pandera_validation",
                f"Pandera validation failed unexpectedly: {exc}",
                details={"dataset_type": dataset_type},
            )
        )


# Column names (case-insensitive) treated as datetime columns.
_DATETIME_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "system_time",
        "timestamp",
        "datetime",
        "date",
        "time",
        "date_time",
        "period",
        "dt",
        "trade_date",
        "trade_time",
        "observation_date",
        "calendar_date",
    }
)

# Core columns considered "required" for a particular dataset type.  When a
# dataset is classified as one of these types but is missing a core column,
# a validation warning is recorded.
_TYPE_CORE_COLUMNS: dict[str, list[str]] = {
    "Order Book Data": ["midpoint", "spread", "buys", "sells"],
    "OHLCV Market Data": ["open", "high", "low", "close"],
    "Trade Data": ["price", "size"],
    "Macroeconomic Time Series": ["gdp", "inflation", "unemployment"],
    "Fundamental Financial Data": ["revenue", "earnings", "eps"],
    "Cross-Sectional Data": ["ticker", "company"],
    "Generic Time Series": [],
}

# Minimum fraction of non-null values that must parse as numeric for an
# object column to be coerced into a numeric dtype.
_NUMERIC_COERCION_THRESHOLD: float = 0.8

# Default maximum file size (250 MB) accepted for upload.  Files larger than
# this are rejected *before* they are read into memory.
_MAX_FILE_SIZE_BYTES: int = 250 * 1024 * 1024

# Mapping of normalized column-name variants to the canonical names that the
# :class:`~core.dataset_classifier.DatasetClassifier` already recognizes.
# This dramatically improves classification accuracy for user CSVs whose
# columns use common spelling variants or suffixes (e.g. ``"open_price"``
# -> ``"open"``, ``"bid_price"`` -> ``"midpoint"``).
_COLUMN_NAME_ALIASES: dict[str, str] = {
    # --- OHLCV ---
    "opening_price": "open",
    "open_price": "open",
    "high_price": "high",
    "highprice": "high",
    "low_price": "low",
    "lowprice": "low",
    "lowest": "low",
    "closing_price": "close",
    "close_price": "close",
    "closing": "close",
    "adj_close_price": "adj_close",
    "adjusted_close": "adj_close",
    "adjclose": "adj_close",
    # --- Order book ---
    "bid_price": "midpoint",
    "bid_price_mean": "midpoint",
    "ask_price": "midpoint",
    "ask_price_mean": "midpoint",
    "best_bid": "midpoint",
    "best_ask": "midpoint",
    "bidask_spread": "spread",
    "bid_ask_spread": "spread",
    "price_spread": "spread",
    "bid_size": "buys",
    "buy_volume": "buys",
    "buy_count": "buys",
    "ask_size": "sells",
    "sell_volume": "sells",
    "sell_count": "sells",
    # --- Trade data ---
    "trade_price": "price",
    "execution_price": "price",
    "trade_volume": "size",
    "order_size": "size",
    "quantity": "size",
    "qty": "size",
    # --- Macro ---
    "gdp_growth": "gdp",
    "gdp_per_capita": "gdp",
    "cpi_index": "cpi",
    "ppi_index": "ppi",
    "unemployment_rate": "unemployment",
    "fed_funds": "federal_funds",
    "federal_funds_rate": "federal_funds",
    "pmi_index": "pmi",
    "retail_sales_total": "retail_sales",
    # --- Fundamental ---
    "annual_revenue": "revenue",
    "total_revenue": "revenue",
    "net_earnings": "earnings",
    "earning_per_share": "eps",
    "price_earnings": "pe_ratio",
    "pe_ratio_": "pe_ratio",
    "book_value_per_share": "book_value",
    "total_debt": "debt",
    "total_dividends": "dividend",
    "market_capitalization": "market_cap",
    "net_debt": "debt",
    # --- Cross-sectional ---
    "company_name": "company",
    "entity_name": "entity",
    "region_name": "region",
}


def _normalize_column_name(col: str) -> str:
    """Normalize a raw column name to a canonical, classifier-friendly form.

    The normalization pipeline is:

    1.  Strip leading / trailing whitespace.
    2.  Convert to lower case.
    3.  Replace spaces, hyphens, and dots with underscores.
    4.  Collapse runs of underscores.
    5.  Apply the :data:`_COLUMN_NAME_ALIASES` lookup table so that common
        spelling variants (e.g. ``"open_price"``) map to the canonical
        indicator names the classifier expects (``"open"``).
    """
    name = str(col).strip().lower()
    name = name.replace("-", "_").replace(".", "_").replace(" ", "_")
    # Collapse repeated underscores.
    while "__" in name:
        name = name.replace("__", "_")
    name = name.strip("_")
    return _COLUMN_NAME_ALIASES.get(name, name)


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count as a human-readable string.

    Handles zero, negative, and very large values gracefully.
    """
    if num_bytes <= 0:
        return "0 B"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(size) < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ValidationIssue:
    """A single validation finding.

    Attributes
    ----------
    severity : str
        ``"error"`` (blocks analysis), ``"warning"`` (non-fatal), or
        ``"info"`` (informational).
    category : str
        The validation category such as ``"file_extension"``,
        ``"readability"``, ``"empty_dataset"``, ``"required_structure"``,
        ``"missing_values"``, ``"duplicate_rows"``, ``"invalid_values"``, or
        ``"unsupported_dataset"``.
    message : str
        A human-readable description of the finding.
    details : dict[str, Any], optional
        Structured key/value data associated with the finding (e.g. column
        name, affected row count, threshold used).  Defaults to an empty dict.
    """

    severity: str
    category: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this issue."""
        return {
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class UploadReport:
    """Structured report produced by :meth:`CSVUploader.validate`.

    Aggregates file metadata, validation issues, and an inspection summary
    (mirroring :class:`~core.data_inspector.DataInspector` plus the dataset
    classification and recommended analyses from the existing pipeline).
    """

    filename: str
    filepath: str
    dataset_name: str = ""
    rows: int = 0
    columns: list[str] = field(default_factory=list)
    n_columns: int = 0
    memory_usage_bytes: int = 0
    memory_usage_human: str = "0 B"
    dtype_summary: dict[str, str] = field(default_factory=dict)
    datetime_columns: dict[str, str | None] = field(default_factory=dict)
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    invalid_values: dict[str, int] = field(default_factory=dict)
    datetime_info: dict[str, Any] = field(default_factory=dict)
    dataset_type: str = "Unknown"
    confidence: float = 0.0
    explanation: str = ""
    matched_columns: list[str] = field(default_factory=list)
    recommended_analyses: list[str] = field(default_factory=list)
    pre_processing: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    is_supported: bool = False
    issues: list[ValidationIssue] = field(default_factory=list)
    dataframe: Any = None  # pandas.DataFrame | None
    # --- Upload metadata -------------------------------------------------
    file_size_bytes: int = 0
    file_size_human: str = "0 B"
    upload_timestamp: str = ""
    processing_time_seconds: float = 0.0
    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def has_errors(self) -> bool:
        """Return ``True`` if any validation issue is an error."""
        return any(issue.severity == "error" for issue in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return only the error-level issues."""
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return only the warning-level issues."""
        return [i for i in self.issues if i.severity == "warning"]

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------

    def set_filename(self, new_name: str) -> None:
        """Update the display filename and derived ``dataset_name``.

        Only the *display* fields are changed; the on-disk file is never
        renamed.  If *new_name* does not end with ``.csv`` the extension is
        appended so that :meth:`CSVUploader.is_csv` stays consistent.

        When the current ``dataset_name`` was derived from the old filename
        stem (i.e. it equals ``Path(self.filename).stem``), it is updated to
        the new stem.  An explicitly-set ``dataset_name`` is preserved.
        """
        old_stem = Path(self.filename).stem
        self.filename = new_name
        if not new_name.lower().endswith(".csv"):
            self.filename = new_name + ".csv"
        if self.dataset_name == old_stem or not self.dataset_name:
            self.dataset_name = Path(self.filename).stem

    def to_dict(self) -> dict[str, Any]:
        """Return a fully JSON-serializable dictionary representation."""
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "dataset_name": self.dataset_name,
            "rows": self.rows,
            "columns": self.columns,
            "n_columns": self.n_columns,
            "memory_usage_bytes": self.memory_usage_bytes,
            "memory_usage_human": self.memory_usage_human,
            "dtype_summary": self.dtype_summary,
            "datetime_columns": self.datetime_columns,
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.categorical_columns,
            "missing_values": self.missing_values,
            "duplicate_rows": self.duplicate_rows,
            "invalid_values": self.invalid_values,
            "datetime_info": self.datetime_info,
            "dataset_type": self.dataset_type,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "matched_columns": self.matched_columns,
            "recommended_analyses": self.recommended_analyses,
            "pre_processing": self.pre_processing,
            "scores": self.scores,
            "is_supported": self.is_supported,
            "has_errors": self.has_errors,
            "file_size_bytes": self.file_size_bytes,
            "file_size_human": self.file_size_human,
            "upload_timestamp": self.upload_timestamp,
            "processing_time_seconds": self.processing_time_seconds,
            "issues": [issue.to_dict() for issue in self.issues],
        }


# ---------------------------------------------------------------------------
# Uploader
# ---------------------------------------------------------------------------


class CSVUploader:
    """Validate and load an arbitrary CSV file into an in-memory DataFrame.

    The uploader performs all data-quality validation in memory, runs the
    existing :class:`~core.data_inspector.DataInspector`,
    :class:`~core.dataset_classifier.DatasetClassifier`, and
    :class:`~core.analysis_planner.AnalysisPlanner` on the resulting
    DataFrame, and produces an :class:`UploadReport`.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the CSV file to upload.  Only used for *reading*; it is
        never written to and never used to derive application paths.
    dataset_name : str, optional
        A display name for the dataset.  Defaults to the file stem.
    parse_dates : bool, default True
        Whether to detect and parse datetime columns in place.
    numeric_coercion_threshold : float, default 0.8
        Minimum fraction of non-null values that must parse as numeric for an
        object column to be coerced into a numeric dtype.
    datetime_names : list of str, optional
        Additional (case-insensitive) column names to treat as datetime
        columns.  Merged with the built-in set.
    max_file_size : int, optional
        Maximum allowed file size in bytes.  Files exceeding this limit
        are rejected before being read into memory.  Defaults to
        250 MB (``_MAX_FILE_SIZE_BYTES``).
    """

    def __init__(
        self,
        file_path: str | Path,
        dataset_name: str | None = None,
        *,
        parse_dates: bool = True,
        numeric_coercion_threshold: float = _NUMERIC_COERCION_THRESHOLD,
        datetime_names: list[str] | None = None,
        max_file_size: int | None = None,
    ) -> None:
        self.original_path: Path = Path(file_path)
        self.filename: str = self.original_path.name
        self._explicit_dataset_name: bool = dataset_name is not None
        self.dataset_name: str = dataset_name or self.original_path.stem
        self.parse_dates: bool = parse_dates
        self.numeric_coercion_threshold: float = numeric_coercion_threshold
        self.max_file_size: int = max_file_size or _MAX_FILE_SIZE_BYTES

        # Merge built-in datetime names with any caller-supplied names.
        self._datetime_names: frozenset[str] = _DATETIME_COLUMN_NAMES | {
            str(n).lower() for n in (datetime_names or [])
        }

        self._df: pd.DataFrame | None = None
        self._report: UploadReport | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_csv(self) -> bool:
        """Return ``True`` if the file has a ``.csv`` extension."""
        return self.original_path.suffix.lower() == ".csv"

    def set_filename(self, new_name: str) -> None:
        """Override the display filename without touching the on-disk file.

        This is useful when the uploader is integrated into a web-form
        workflow where the user's original filename differs from the
        temporary file path used for storage.  The *new_name* is used
        purely for display purposes; it does **not** affect where the file
        is read from.
        """
        self.filename = new_name
        if not new_name.lower().endswith(".csv"):
            self.filename = new_name + ".csv"
        # If no explicit dataset_name was supplied, derive from the new name.
        if not self._explicit_dataset_name:
            self.dataset_name = Path(self.filename).stem

    def validate(self) -> UploadReport:
        """Validate the CSV and build an :class:`UploadReport`.

        Never raises for validation problems — every problem is captured as
        a :class:`ValidationIssue`.  Catastrophic failures (missing file,
        unreadable, unparseable, or empty) yield a report with
        ``is_supported=False`` and ``dataframe=None``.  The result is cached.
        """
        if self._report is not None:
            return self._report

        issues: list[ValidationIssue] = []
        start_time = time.perf_counter()

        # --- 1. File extension -------------------------------------------
        if not self.is_csv:
            issues.append(
                ValidationIssue(
                    "error",
                    "file_extension",
                    f"Only .csv files are supported (received '{self.original_path.suffix}').",
                )
            )
            report = self._empty_report(issues)
            self._report = report
            return report

        # --- 2. File readability -----------------------------------------
        if not self.original_path.is_file():
            issues.append(
                ValidationIssue(
                    "error",
                    "readability",
                    f"File does not exist or is not a regular file: {self.filename}",
                    details={"path": str(self.original_path)},
                )
            )
            report = self._empty_report(issues)
            self._report = report
            return report

        if not os.access(str(self.original_path), os.R_OK):
            issues.append(
                ValidationIssue(
                    "error",
                    "readability",
                    f"File exists but is not readable: {self.filename}",
                    details={"path": str(self.original_path)},
                )
            )
            report = self._empty_report(issues)
            self._report = report
            return report

        # --- 2.5. File size check ------------------------------------------
        file_size = self.original_path.stat().st_size
        file_size_human = _format_bytes(file_size)
        if file_size > self.max_file_size:
            issues.append(
                ValidationIssue(
                    "error",
                    "file_size",
                    f"File is {file_size_human} which exceeds the maximum "
                    f"allowed size of {_format_bytes(self.max_file_size)}.",
                    details={
                        "file_size_bytes": file_size,
                        "file_size_human": file_size_human,
                        "max_size_bytes": self.max_file_size,
                        "max_size_human": _format_bytes(self.max_file_size),
                    },
                )
            )
            report = self._empty_report(issues)
            self._report = report
            return report

        # --- 3. Load into memory (no permanent write) --------------------
        try:
            df = pd.read_csv(self.original_path)
        except pd.errors.EmptyDataError:
            issues.append(
                ValidationIssue(
                    "error",
                    "empty_dataset",
                    "File is empty (no header or data rows found).",
                )
            )
            report = self._empty_report(issues)
            self._report = report
            return report
        except Exception as exc:  # report any parse failure
            issues.append(
                ValidationIssue(
                    "error",
                    "readability",
                    f"File could not be parsed as CSV: {exc}",
                )
            )
            report = self._empty_report(issues)
            self._report = report
            return report

        self._df = df
        # Normalize column names (strip + alias mapping) so that common
        # spelling variants map to canonical indicator names.
        df.columns = [str(_normalize_column_name(c)) for c in df.columns]

        # --- 4. Empty dataset --------------------------------------------
        if df.shape[0] == 0:
            issues.append(
                ValidationIssue(
                    "error",
                    "empty_dataset",
                    "Dataset contains 0 data rows.",
                    details={"rows": 0, "columns": int(df.shape[1])},
                )
            )
        if df.shape[1] == 0:
            issues.append(
                ValidationIssue(
                    "error",
                    "empty_dataset",
                    "Dataset contains 0 columns.",
                )
            )

        # --- 5. Datetime detection + parsing + invalid-timestamp check ---
        invalid_values: dict[str, int] = {}
        datetime_columns, datetime_info = self._detect_and_parse_datetime(
            df, invalid_values, issues
        )

        # --- 6. Numeric column detection + invalid-value check ----------
        numeric_columns = self._detect_and_coerce_numeric(df, invalid_values, issues)

        # --- 7. Missing values -------------------------------------------
        missing_values = {
            str(col): int(count) for col, count in df.isnull().sum().items() if count > 0
        }
        if missing_values:
            issues.append(
                ValidationIssue(
                    "warning",
                    "missing_values",
                    f"Missing values detected in {len(missing_values)} column(s).",
                )
            )

        # --- 8. Duplicate rows -------------------------------------------
        duplicate_rows = int(df.duplicated().sum())
        if duplicate_rows:
            issues.append(
                ValidationIssue(
                    "warning",
                    "duplicate_rows",
                    f"{duplicate_rows} fully duplicate row(s) detected.",
                    details={"count": duplicate_rows},
                )
            )

        # --- 9. Invalid values -------------------------------------------
        if invalid_values:
            total_invalid = sum(invalid_values.values())
            issues.append(
                ValidationIssue(
                    "warning",
                    "invalid_values",
                    f"{total_invalid} invalid value(s) coerced to missing.",
                )
            )

        # --- 10. Classify + plan (existing pipeline) ---------------------
        inspection = DataInspector(df).inspect()
        classification = DatasetClassifier(df).classify()
        plan = AnalysisPlanner(df, classification=classification, inspection=inspection).plan()

        # --- 10b. Pandera validation for structural safety ----------------
        _apply_pandera_validation(df, classification.dataset_type, issues)

        categorical_columns = [
            str(c)
            for c in df.columns
            if str(c) not in numeric_columns and str(c) not in datetime_columns
        ]

        # --- 11. Required data structure ---------------------------------
        self._check_required_structure(df, classification.dataset_type, issues)

        # --- 12. Supported dataset type ----------------------------------
        is_supported = self._determine_support(
            df, classification, numeric_columns, datetime_columns, issues
        )

        memory_usage = df.memory_usage(index=False, deep=True)
        total_memory = int(memory_usage.sum())

        report = UploadReport(
            filename=self.filename,
            filepath=str(self.original_path.resolve()),
            dataset_name=self.dataset_name,
            rows=int(df.shape[0]),
            columns=[str(c) for c in df.columns],
            n_columns=int(df.shape[1]),
            memory_usage_bytes=total_memory,
            memory_usage_human=_format_bytes(total_memory),
            dtype_summary={str(c): str(df[c].dtype) for c in df.columns},
            datetime_columns={c: datetime_info[c]["frequency"] for c in datetime_columns},
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            missing_values=missing_values,
            duplicate_rows=duplicate_rows,
            invalid_values=invalid_values,
            datetime_info=datetime_info,
            dataset_type=classification.dataset_type,
            confidence=float(classification.confidence),
            explanation=classification.explanation,
            matched_columns=list(classification.matched_columns),
            recommended_analyses=list(plan.engines),
            pre_processing=list(plan.pre_processing),
            scores=dict(classification.scores),
            is_supported=is_supported,
            issues=issues,
            dataframe=df,
            file_size_bytes=file_size,
            file_size_human=file_size_human,
            upload_timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            processing_time_seconds=round(time.perf_counter() - start_time, 3),
        )
        self._report = report
        return report

    def load(self) -> pd.DataFrame:
        """Validate (if needed) and return the in-memory DataFrame.

        Returns
        -------
        pandas.DataFrame
            The loaded, validated DataFrame.

        Raises
        ------
        ValueError
            If the dataset is not supported (e.g. empty, unreadable, or no
            analyzable columns) and therefore cannot be loaded.
        """
        report = self.validate()
        if report.dataframe is None:
            raise ValueError(
                f"Dataset '{self.filename}' could not be loaded: "
                + ("; ".join(e.message for e in report.errors) or "unsupported")
            )
        return report.dataframe

    @property
    def report(self) -> UploadReport:
        """Return the cached report, validating first if required."""
        return self.validate()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _empty_report(self, issues: list[ValidationIssue]) -> UploadReport:
        """Build a minimal report for files that could not be loaded."""
        file_size = 0
        file_size_human = "0 B"
        try:
            if self.original_path.is_file():
                file_size = self.original_path.stat().st_size
                file_size_human = _format_bytes(file_size)
        except OSError:
            pass
        return UploadReport(
            filename=self.filename,
            filepath=str(self.original_path.resolve()),
            dataset_name=self.dataset_name,
            issues=issues,
            is_supported=False,
            file_size_bytes=file_size,
            file_size_human=file_size_human,
            upload_timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def _is_datetime_name(self, col: str) -> bool:
        """Return ``True`` if *col* looks like a datetime column by name."""
        c = str(col).lower()
        if c in self._datetime_names:
            return True
        if c.endswith(("_date", "_time", "_at")):
            return True
        return any(kw in c for kw in ("date", "time", "timestamp", "datetime"))

    def _detect_and_parse_datetime(
        self,
        df: pd.DataFrame,
        invalid_values: dict[str, int],
        issues: list[ValidationIssue],
    ) -> tuple[list[str], dict[str, Any]]:
        """Detect datetime columns, parse them in place, count invalid values.

        Returns a ``(datetime_columns, datetime_info)`` pair.
        """
        datetime_columns: list[str] = []
        datetime_info: dict[str, Any] = {}

        for col in list(df.columns):
            if not self._is_datetime_name(col):
                continue
            self._parse_datetime_column(df, col, invalid_values, datetime_info, issues)
            datetime_columns.append(col)

        if datetime_columns:
            issues.append(
                ValidationIssue(
                    "info",
                    "datetime_columns",
                    f"Datetime column(s) detected and parsed: {datetime_columns}.",
                )
            )
        return datetime_columns, datetime_info

    def _parse_datetime_column(
        self,
        df: pd.DataFrame,
        col: str,
        invalid_values: dict[str, int],
        datetime_info: dict[str, Any],
        issues: list[ValidationIssue],
    ) -> None:
        """Parse a single column as datetime in place and record details."""
        if not self.parse_dates:
            datetime_info[col] = {
                "original_missing": int(as_series(df[col]).isna().sum()),
                "parse_errors": 0,
                "frequency": None,
                "min": None,
                "max": None,
            }
            return
        original_missing = int(as_series(df[col]).isna().sum())
        parsed = to_datetime_lenient(as_series(df[col]), errors="coerce")
        coerce_missing = int(parsed.isna().sum())
        invalid = max(0, coerce_missing - original_missing)
        if invalid:
            invalid_values[col] = invalid + invalid_values.get(col, 0)
            issues.append(
                ValidationIssue(
                    "warning",
                    "invalid_values",
                    f"Column '{col}' has {invalid} unparseable timestamp value(s).",
                )
            )

        df[col] = parsed
        freq = self._infer_frequency(parsed)
        notna = parsed.dropna()
        datetime_info[col] = {
            "dtype": str(parsed.dtype),
            "original_missing": original_missing,
            "parse_errors": invalid,
            "frequency": freq,
            "min": str(notna.min()) if not notna.empty else None,
            "max": str(notna.max()) if not notna.empty else None,
        }

    def _infer_frequency(self, series: pd.Series) -> str | None:
        """Infer the pandas frequency string for a datetime series."""
        values = series.dropna().sort_values()
        if len(values) < 3:
            return None
        try:
            freq: str | None = pd.infer_freq(values)
            return freq
        except (ValueError, TypeError):
            return None

    def _detect_and_coerce_numeric(
        self,
        df: pd.DataFrame,
        invalid_values: dict[str, int],
        issues: list[ValidationIssue],
    ) -> list[str]:
        """Detect numeric columns and coerce mostly-numeric object columns.

        Object columns where almost every non-null value parses as numeric
        are coerced into a numeric dtype (invalid values become ``NaN``).
        Returns the list of numeric column names and populates
        *invalid_values* with any coercion failures.
        """
        numeric_columns: list[str] = []
        for col in list(df.columns):
            s = as_series(df[col])
            if pd.api.types.is_numeric_dtype(s):
                numeric_columns.append(str(col))
                continue
            if s.dtype != object and not pd.api.types.is_string_dtype(s):
                continue

            # Attempt numeric coercion to discover "invalid" numeric values.
            coerced = as_series(pd.to_numeric(s, errors="coerce"))
            original_missing = int(s.isna().sum())
            coerce_missing = int(coerced.isna().sum())
            invalid = max(0, coerce_missing - original_missing)
            non_null = int(s.notna().sum())

            if non_null == 0:
                continue

            numeric_rate = (non_null - invalid) / non_null

            # Only treat as numeric (and flag invalid entries) when the
            # column is *mostly* numeric; otherwise it is treated as
            # categorical and stray non-numeric values are not reported as
            # "invalid" (they are simply category values).
            if numeric_rate >= self.numeric_coercion_threshold and (non_null - invalid) > 0:
                if invalid:
                    invalid_values[str(col)] = invalid + invalid_values.get(str(col), 0)
                    issues.append(
                        ValidationIssue(
                            "warning",
                            "invalid_values",
                            f"Column '{col}' has {invalid} non-numeric value(s).",
                        )
                    )
                df[col] = coerced
                numeric_columns.append(str(col))

        return numeric_columns

    def _check_required_structure(
        self,
        df: pd.DataFrame,
        dataset_type: str,
        issues: list[ValidationIssue],
    ) -> None:
        """Warn if the classified type is missing its core columns."""
        core = _TYPE_CORE_COLUMNS.get(dataset_type, [])
        if not core:
            return
        columns_lower = {str(c).lower() for c in df.columns}
        missing = [name for name in core if name not in columns_lower]
        if missing:
            issues.append(
                ValidationIssue(
                    "warning",
                    "required_structure",
                    f"Dataset type '{dataset_type}' may be missing "
                    f"recommended column(s): {missing}. Analyses requiring "
                    f"these columns will be skipped.",
                )
            )

    def _determine_support(
        self,
        df: pd.DataFrame,
        classification: Any,
        numeric_columns: list[str],
        datetime_columns: list[str],
        issues: list[ValidationIssue],
    ) -> bool:
        """Decide whether the dataset can support any analysis."""
        if df.shape[0] == 0 or df.shape[1] == 0:
            return False

        has_numeric = bool(numeric_columns)
        has_datetime = bool(datetime_columns)

        if not has_numeric and not has_datetime:
            issues.append(
                ValidationIssue(
                    "error",
                    "unsupported_dataset",
                    "Dataset has no numeric or datetime columns; no analysis can be performed.",
                )
            )
            return False

        if (
            classification.dataset_type == "Generic Time Series"
            and classification.confidence < 0.2
            and not has_numeric
        ):
            issues.append(
                ValidationIssue(
                    "error",
                    "unsupported_dataset",
                    f"Dataset could not be classified as a supported type "
                    f"(confidence {classification.confidence:.0%}).",
                )
            )
            return False

        return True
