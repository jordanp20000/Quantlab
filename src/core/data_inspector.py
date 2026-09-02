"""DataFrame inspection for QuantLab trading data.

This module provides the :class:`DataInspector` class, which inspects any
loaded pandas DataFrame and produces a structured report covering:

* Numeric, categorical, and datetime column classification
* Missing-value counts per column
* Duplicate-row detection
* Timestamp frequency inference for datetime columns
* Summary statistics for numeric columns
* Per-column memory usage
* Overall dataset size (rows x columns)

The results are returned as an :class:`InspectionResult` dataclass so that
callers can access individual fields programmatically or serialize the
entire report to a dictionary.

Typical usage::

    from core.data_inspector import DataInspector

    inspector = DataInspector(df)
    report = inspector.inspect()
    print(report.dataset_size)
    print(report.missing_values)
    print(report.column_statistics)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Literal
import warnings

import pandas as pd

logger = logging.getLogger(__name__)


def _column(df: pd.DataFrame, key: str) -> pd.Series:
    """Return ``df[key]`` narrowed to a Series.

    pandas 3.x types ``DataFrame.__getitem__`` as returning a
    ``Series | DataFrame`` union.  A scalar key always yields a Series
    at runtime, so assert that here for the type checker.
    """
    col = df[key]
    if isinstance(col, pd.Series):
        return col
    raise TypeError(f"Column {key!r} selection did not return a Series")


def to_datetime_lenient(
    series: pd.Series, errors: Literal["raise", "coerce"] = "raise"
) -> pd.Series:
    """Parse *series* as datetimes, tolerating mixed formats silently.

    Tries pandas' fast, format-inferring parser first.  When pandas cannot
    infer a single consistent format it either raises ``ValueError`` or
    emits a "Could not infer format" ``UserWarning``; in that case the
    parse is retried per element with ``format="mixed"``.  The result is
    identical while warning noise never reaches the terminal.
    """
    with warnings.catch_warnings():
        # Promote the "Could not infer format" warning to an error so the
        # slow, per-element fallback below is used instead.
        warnings.simplefilter("error", UserWarning)
        try:
            return pd.to_datetime(series, errors=errors)
        except (ValueError, UserWarning):
            pass
    return pd.to_datetime(series, errors=errors, format="mixed")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class InspectionResult:
    """Structured container for the output of :meth:`DataInspector.inspect`.

    All fields are plain Python / pandas objects so that the result can be
    easily serialized, logged, or inspected programmatically.

    Attributes
    ----------
    numeric_columns : list of str
        Names of columns whose dtype is numeric (int, float, bool).
    categorical_columns : list of str
        Names of columns whose dtype is object, string, or category.
    datetime_columns : list of str
        Names of columns whose dtype is datetime-like.
    missing_values : dict
        Mapping from column name to the number of missing (NaN/NaT) values
        in that column.  Only columns with at least one missing value are
        included.
    duplicate_rows : int
        Number of fully-duplicate rows in the DataFrame.
    timestamp_frequency : dict
        Mapping from datetime column name to the inferred frequency string
        (e.g. ``"1min"``, ``"D"``) as returned by
        :func:`pandas.infer_freq`.  Columns where the frequency cannot be
        inferred are mapped to ``None``.
    column_statistics : pandas.DataFrame
        The result of :meth:`pandas.DataFrame.describe` for numeric columns,
        transposed so that each row is a column.  Empty if there are no
        numeric columns.
    memory_usage : dict
        Mapping from column name to memory usage in bytes (as reported by
        :meth:`pandas.DataFrame.memory_usage`).
    dataset_size : tuple of int
        ``(n_rows, n_columns)`` — the shape of the DataFrame.
    """

    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    timestamp_frequency: dict[str, str | None] = field(default_factory=dict)
    column_statistics: pd.DataFrame = field(default_factory=pd.DataFrame)
    memory_usage: dict[str, int] = field(default_factory=dict)
    dataset_size: tuple[int, int] = (0, 0)
    possible_asset_identifier: str | None = None
    possible_timeframe: str | None = None
    possible_datetime_column: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        The ``column_statistics`` DataFrame is converted to a nested
        dictionary so that the entire result is JSON-serializable.

        Returns
        -------
        dict
            A dictionary representation of the inspection result.
        """
        return {
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.categorical_columns,
            "datetime_columns": self.datetime_columns,
            "missing_values": self.missing_values,
            "duplicate_rows": self.duplicate_rows,
            "timestamp_frequency": self.timestamp_frequency,
            "column_statistics": self.column_statistics.to_dict(),
            "memory_usage": self.memory_usage,
            "dataset_size": self.dataset_size,
            "possible_asset_identifier": self.possible_asset_identifier,
            "possible_timeframe": self.possible_timeframe,
            "possible_datetime_column": self.possible_datetime_column,
        }


# ---------------------------------------------------------------------------
# Inspector
# ---------------------------------------------------------------------------


class DataInspector:
    """Inspect a pandas DataFrame and produce a structured report.

    The inspector classifies columns by dtype, counts missing values and
    duplicate rows, infers timestamp frequencies, computes summary
    statistics, and measures memory usage — all in a single call to
    :meth:`inspect`.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to inspect.  A reference is stored internally; the
        DataFrame is **not** copied, so callers should avoid mutating it
        while the inspector is in use.

    Attributes
    ----------
    df : pandas.DataFrame
        The DataFrame being inspected.

    Examples
    --------
    >>> from core.data_inspector import DataInspector
    >>> inspector = DataInspector(df)
    >>> report = inspector.inspect()
    >>> report.dataset_size
    (10000, 156)
    >>> report.numeric_columns[:3]
    ['price', 'volume', 'returns']
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.df: pd.DataFrame = df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def inspect(self) -> InspectionResult:
        """Run a full inspection of the DataFrame.

        This is the main entry point.  It delegates to a set of private
        helper methods, each responsible for one aspect of the report, and
        assembles the results into an :class:`InspectionResult`.

        Returns
        -------
        InspectionResult
            A structured object containing all inspection findings.
        """
        logger.info(
            "Inspecting DataFrame: %d rows x %d columns",
            self.df.shape[0],
            self.df.shape[1],
        )

        return InspectionResult(
            numeric_columns=self._get_numeric_columns(),
            categorical_columns=self._get_categorical_columns(),
            datetime_columns=self._get_datetime_columns(),
            missing_values=self._get_missing_values(),
            duplicate_rows=self._get_duplicate_rows(),
            timestamp_frequency=self._get_timestamp_frequency(),
            column_statistics=self._get_column_statistics(),
            memory_usage=self._get_memory_usage(),
            dataset_size=self.df.shape,
            possible_asset_identifier=self._detect_asset_identifier(),
            possible_timeframe=self._detect_timeframe(),
            possible_datetime_column=self._detect_datetime_column(),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_numeric_columns(self) -> list[str]:
        """Return the names of all numeric columns.

        Numeric dtypes include ``int*``, ``float*``, and ``bool``.
        """
        numeric_df = self.df.select_dtypes(include="number")
        return numeric_df.columns.tolist()

    def _get_categorical_columns(self) -> list[str]:
        """Return the names of all categorical / object columns.

        This includes columns with ``object``, ``string``, or ``category``
        dtypes.
        """
        cat_df = self.df.select_dtypes(include=["object", "string", "category"])
        return cat_df.columns.tolist()

    def _get_datetime_columns(self) -> list[str]:
        """Return the names of all datetime columns.

        This includes columns with ``datetime64`` or ``timedelta64`` dtypes,
        including timezone-aware variants (e.g. ``datetime64[ns, UTC]``).
        ``select_dtypes`` is used first for efficiency, and any
        timezone-aware datetime columns that it misses are caught with
        :func:`pandas.api.types.is_datetime64_any_dtype`.
        """
        dt_df = self.df.select_dtypes(include=["datetime", "timedelta"])
        cols = set(dt_df.columns.tolist())
        # select_dtypes does not catch timezone-aware datetime columns
        # (e.g. datetime64[ns, UTC]) in all pandas versions, so we
        # supplement with an explicit dtype check.
        for col in self.df.columns:
            if col not in cols and pd.api.types.is_datetime64_any_dtype(self.df[col]):
                cols.add(col)
        return list(cols)

    def _get_missing_values(self) -> dict[str, int]:
        """Return a mapping of column name to missing-value count.

        Only columns that have at least one missing value are included.
        """
        missing = self.df.isnull().sum()
        return {str(col): int(count) for col, count in missing.items() if count > 0}

    def _get_duplicate_rows(self) -> int:
        """Return the number of fully-duplicate rows."""
        return int(self.df.duplicated().sum())

    def _get_timestamp_frequency(self) -> dict[str, str | None]:
        """Infer the frequency of each datetime column.

        Uses :func:`pandas.infer_freq` on the sorted values of each
        datetime column.  If the frequency cannot be inferred (e.g. the
        column has fewer than three values or the timestamps are
        irregular), the column is mapped to ``None``.

        Returns
        -------
        dict
            Mapping from datetime column name to the inferred frequency
            string, or ``None`` if it could not be inferred.
        """
        result: dict[str, str | None] = {}
        for col in self._get_datetime_columns():
            series = _column(self.df, col).dropna().sort_values()
            if len(series) < 3:
                # infer_freq requires at least 3 observations
                result[col] = None
                continue
            try:
                freq = pd.infer_freq(series)
            except (ValueError, TypeError):
                freq = None
            result[col] = freq
        return result

    def _get_column_statistics(self) -> pd.DataFrame:
        """Return summary statistics for numeric columns.

        Wraps :meth:`pandas.DataFrame.describe` and transposes the result
        so that each row corresponds to a column.  If there are no numeric
        columns, an empty DataFrame is returned.
        """
        numeric_cols = self._get_numeric_columns()
        if not numeric_cols:
            return pd.DataFrame()
        return self.df[numeric_cols].describe().T

    def _get_memory_usage(self) -> dict[str, int]:
        """Return per-column memory usage in bytes.

        Uses :meth:`pandas.DataFrame.memory_usage` with ``index=False`` so
        that only column-level memory is reported (not the index).
        """
        usage = self.df.memory_usage(index=False, deep=True)
        return {str(col): int(mem) for col, mem in usage.items()}

    # Name patterns that commonly identify an asset / instrument.
    _ASSET_IDENTIFIER_NAMES: frozenset[str] = frozenset({
        "symbol", "ticker", "asset", "instrument", "instrument_id",
        "asset_id", "name",
    })

    _DATETIME_COLUMN_NAMES: frozenset[str] = frozenset({
        "system_time", "timestamp", "datetime", "date", "time",
        "date_time", "period", "dt", "trade_date", "trade_time",
        "observation_date", "calendar_date",
    })

    def _detect_asset_identifier(self) -> str | None:
        """Detect the column that best represents an asset identifier."""
        columns_lower = {str(c).lower(): c for c in self.df.columns}
        for name in self._ASSET_IDENTIFIER_NAMES:
            if name in columns_lower:
                return columns_lower[name]
        cat_cols = self._get_categorical_columns()
        for col in cat_cols:
            if self.df[col].nunique() == 1:
                return col
        return None

    def _detect_datetime_column(self) -> str | None:
        """Detect the primary datetime column."""
        dt_cols = self._get_datetime_columns()
        if dt_cols:
            columns_lower = {str(c).lower(): c for c in dt_cols}
            for name in self._DATETIME_COLUMN_NAMES:
                if name in columns_lower:
                    return columns_lower[name]
            return str(dt_cols[0])
        for col in self._get_categorical_columns():
            parsed = to_datetime_lenient(_column(self.df, col), errors="coerce")
            if parsed.notna().any():
                return col
        return None

    def _detect_timeframe(self) -> str | None:
        """Infer the dataset frequency / timeframe."""
        freq_map = self._get_timestamp_frequency()
        if not freq_map:
            return None
        for freq in freq_map.values():
            if freq is not None:
                return freq
        return None

