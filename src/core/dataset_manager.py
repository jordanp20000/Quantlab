"""Dataset management for QuantLab raw trading data.

This module provides the :class:`DatasetManager` class, which automatically
discovers, validates, and caches raw trading datasets stored in the
``data/raw/`` directory.

Filenames are expected to follow the convention ``{ASSET}_{TIMEFRAME}.csv``
(e.g. ``BTC_1min.csv``, ``ADA_1sec.csv``).

Typical usage::

    from core.dataset_manager import DatasetManager

    dm = DatasetManager()
    print(dm.list_assets())          # ['ADA', 'BTC', 'ETH']
    print(dm.list_timeframes('BTC'))  # ['1min', '1sec', '5min']
    df = dm.load('BTC', '1min')      # cached after first call
"""

from __future__ import annotations

from collections.abc import Iterable
import logging
from pathlib import Path
import re

import pandas as pd

from .data_inspector import to_datetime_lenient
from pandas_utils import as_series

logger = logging.getLogger(__name__)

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


class DatasetManager:
    """Discover, validate, and cache raw trading datasets.

    The manager scans a directory (defaulting to ``data/raw/`` relative to
    the project root) for CSV files whose names follow the
    ``{ASSET}_{TIMEFRAME}.csv`` convention.  It builds an in-memory index
    of available *assets* and *timeframes*, validates that each file
    contains the required columns, and caches loaded DataFrames so that
    repeated calls to :meth:`load` are fast and avoid redundant I/O.

    Parameters
    ----------
    raw_dir : str or pathlib.Path, optional
        Path to the directory containing raw CSV files.  If *None*, the
        manager resolves ``data/raw/`` relative to the project root
        (two levels above this file's package directory).
    required_columns : iterable of str, optional
        Column names that every dataset must contain.  Defaults to an
        empty set (no columns required -- the manager is dataset-agnostic).
    parse_dates : bool, optional
        Whether to parse common datetime columns (e.g. ``system_time``,
        ``timestamp``, ``date``, etc.) as datetime when loading, by
        default ``True``.

    Attributes
    ----------
    raw_dir : pathlib.Path
        The directory being scanned.
    required_columns : frozenset of str
        The set of column names validated on every load.

    Examples
    --------
    >>> from core.dataset_manager import DatasetManager
    >>> dm = DatasetManager()
    >>> dm.list_assets()
    ['ADA', 'BTC', 'ETH']
    >>> dm.list_timeframes('BTC')
    ['1min', '1sec', '5min']
    >>> df = dm.load('BTC', '1min')
    >>> df.shape
    (10000, 150)
    """

    # No columns are required by default.  The DatasetManager is fully
    # dataset-agnostic: it discovers, loads, and caches any CSV that
    # follows the {ASSET}_{TIMEFRAME}.csv naming convention.  Column
    # requirements are enforced later, only when a specific analysis
    # engine actually needs them (see CapabilityDetector).
    DEFAULT_REQUIRED_COLUMNS: frozenset[str] = frozenset()

    # Filename pattern: {ASSET}_{TIMEFRAME}.csv
    # The asset is everything before the *last* underscore; the timeframe
    # is everything after it (e.g. "BTC_1min" -> asset="BTC", timeframe="1min").
    _FILENAME_PATTERN: re.Pattern[str] = re.compile(r"^(.+)_(.+)\.csv$")

    def __init__(
        self,
        raw_dir: str | Path | None = None,
        required_columns: Iterable[str] | None = None,
        parse_dates: bool = True,
    ) -> None:
        if raw_dir is None:
            # Resolve data/raw/ relative to the project root.
            # This file lives at src/core/dataset_manager.py, so the
            # project root is two levels up.
            project_root = Path(__file__).resolve().parents[2]
            raw_dir = project_root / "data" / "raw"

        self.raw_dir: Path = Path(raw_dir)
        self.required_columns: frozenset[str] = frozenset(
            required_columns or self.DEFAULT_REQUIRED_COLUMNS
        )
        self._parse_dates: bool = parse_dates

        # Index: asset -> set of timeframes
        self._index: dict[str, set[str]] = {}
        # Cache: cache_key -> DataFrame
        # Keys are resolved file paths (strings) so that both ``load``
        # and ``load_file`` share the same cache.
        self._cache: dict[str, pd.DataFrame] = {}

        self._scan()

    # ------------------------------------------------------------------
    # Scanning / discovery
    # ------------------------------------------------------------------

    def _scan(self) -> None:
        """Scan the raw directory and rebuild the asset/timeframe index.

        Files whose names do not match the ``{ASSET}_{TIMEFRAME}.csv``
        convention are silently skipped.
        """
        self._index = {}

        if not self.raw_dir.is_dir():
            logger.warning("Raw data directory does not exist: %s", self.raw_dir)
            return

        for filepath in sorted(self.raw_dir.glob("*.csv")):
            match = self._FILENAME_PATTERN.match(filepath.name)
            if match:
                asset, timeframe = match.group(1), match.group(2)
                self._index.setdefault(asset, set()).add(timeframe)
            else:
                logger.debug(
                    "Skipping file with unexpected name format: %s",
                    filepath.name,
                )

        logger.info(
            "Scanned %s: found %d asset(s), %d dataset(s)",
            self.raw_dir,
            len(self._index),
            sum(len(tfs) for tfs in self._index.values()),
        )

    def refresh(self) -> None:
        """Re-scan the raw directory to pick up newly added or removed files.

        The cache is **not** cleared; previously loaded datasets remain
        cached.  Use :meth:`clear_cache` to also reset the cache.
        """
        self._scan()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_assets(self) -> list[str]:
        """Return a sorted list of available asset names.

        Returns
        -------
        list of str
            Asset names discovered in the raw data directory, sorted
            alphabetically.
        """
        return sorted(self._index)

    def list_timeframes(self, asset: str) -> list[str]:
        """Return a sorted list of timeframes available for *asset*.

        Parameters
        ----------
        asset : str
            The asset name (e.g. ``"BTC"``).

        Returns
        -------
        list of str
            Timeframe strings (e.g. ``["1min", "1sec", "5min"]``), sorted
            alphabetically.

        Raises
        ------
        ValueError
            If *asset* is not found among the available assets.
        """
        if asset not in self._index:
            available = self.list_assets()
            raise ValueError(f"Asset '{asset}' not found. Available assets: {available}")
        return sorted(self._index[asset])

    def list_datasets(self) -> list[tuple[str, str]]:
        """Return a sorted list of all available (asset, timeframe) pairs.

        Returns
        -------
        list of tuple[str, str]
            Each tuple is ``(asset, timeframe)``.  The list is sorted
            first by asset, then by timeframe.
        """
        return sorted((asset, tf) for asset, timeframes in self._index.items() for tf in timeframes)

    def load(
        self,
        asset: str,
        timeframe: str,
        *,
        copy: bool = True,
    ) -> pd.DataFrame:
        """Load and cache the dataset for *asset* and *timeframe*.

        On the first call the CSV file is read from disk, validated
        against :attr:`required_columns`, and stored in the cache.
        Subsequent calls with the same arguments return the cached
        DataFrame (a copy by default) without touching the disk.

        Parameters
        ----------
        asset : str
            The asset name (e.g. ``"BTC"``).
        timeframe : str
            The timeframe string (e.g. ``"1min"``).
        copy : bool, optional
            If *True* (the default), return a shallow copy of the cached
            DataFrame so that callers cannot accidentally mutate the
            cache.  Set to *False* for maximum performance when the
            caller promises not to modify the result.

        Returns
        -------
        pandas.DataFrame
            The loaded trading data.

        Raises
        ------
        ValueError
            If *asset* or *timeframe* is not found, or if the dataset
            is missing one or more required columns.
        FileNotFoundError
            If the expected CSV file does not exist on disk.
        """
        # Validate asset
        if asset not in self._index:
            available = self.list_assets()
            raise ValueError(f"Asset '{asset}' not found. Available assets: {available}")

        # Validate timeframe
        if timeframe not in self._index[asset]:
            available = self.list_timeframes(asset)
            raise ValueError(
                f"Timeframe '{timeframe}' not available for asset '{asset}'. "
                f"Available timeframes: {available}"
            )

        filepath = self._resolve_path(asset, timeframe)
        cache_key = str(filepath.resolve())

        # Return cached copy if available
        if cache_key in self._cache:
            df = self._cache[cache_key]
            return df.copy() if copy else df

        if not filepath.is_file():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        try:
            df = pd.read_csv(filepath)
        except Exception as exc:
            raise OSError(f"Failed to read CSV file {filepath}: {exc}") from exc

        # Optionally parse the system_time column
        if self._parse_dates and "system_time" in df.columns:
            df["system_time"] = to_datetime_lenient(as_series(df["system_time"]))

        # Validate required columns
        missing = self.required_columns - set(df.columns)
        if missing:
            raise ValueError(
                f"Dataset '{filepath.name}' is missing required columns: {sorted(missing)}"
            )

        self._cache[cache_key] = df
        logger.info("Loaded and cached dataset: %s", filepath.name)
        return df.copy() if copy else df

    def load_file(
        self,
        filepath: str | Path,
        *,
        required_columns: Iterable[str] | None = None,
        parse_dates: bool | None = None,
        copy: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        """Load and cache a CSV file by path.

        This is the generic file-loading method that serves as the single
        entry point for all CSV reading in the application.  It reads the
        file, optionally parses the ``system_time`` column as datetime,
        validates required columns, and caches the result.

        Parameters
        ----------
        filepath : str or pathlib.Path
            Path to the CSV file to load.
        required_columns : iterable of str, optional
            Column names that the dataset must contain.  If *None* (the
            default), uses :attr:`required_columns`.
        parse_dates : bool, optional
            Whether to parse the ``system_time`` column as datetime.  If
            *None* (the default), uses the manager's ``parse_dates``
            setting.
        copy : bool, optional
            If *True* (the default), return a shallow copy of the cached
            DataFrame so that callers cannot accidentally mutate the
            cache.
        **kwargs
            Additional keyword arguments passed to
            :func:`pandas.read_csv` (e.g. ``nrows``, ``usecols``,
            ``dtype``).  When any keyword arguments are provided, the
            result is **not** cached, because the loaded data may be a
            partial or modified view of the file.

        Returns
        -------
        pandas.DataFrame
            The loaded data.

        Raises
        ------
        FileNotFoundError
            If the file does not exist at the given path.
        ValueError
            If the dataset is missing one or more required columns.
        IOError
            If the CSV file cannot be read.
        """
        filepath = Path(filepath)
        cache_key = str(filepath.resolve())

        # Return cached copy if available (only when no extra kwargs)
        if cache_key in self._cache and not kwargs:
            df = self._cache[cache_key]
            return df.copy() if copy else df

        if not filepath.is_file():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        try:
            df = pd.read_csv(filepath, **kwargs)
        except Exception as exc:
            raise OSError(f"Failed to read CSV file {filepath}: {exc}") from exc

        # Optionally parse datetime columns.  Common datetime column
        # names are detected generically so the manager is not tied to
        # any single dataset column names.
        effective_parse_dates = self._parse_dates if parse_dates is None else parse_dates
        if effective_parse_dates:
            for col in df.columns:
                if str(col).lower() in _DATETIME_COLUMN_NAMES:
                    df[col] = to_datetime_lenient(df[col], errors="coerce")

        # Validate required columns
        effective_required = (
            frozenset(required_columns) if required_columns is not None else self.required_columns
        )
        missing = effective_required - set(df.columns)
        if missing:
            raise ValueError(
                f"Dataset '{filepath.name}' is missing required columns: {sorted(missing)}"
            )

        # Cache only when no extra kwargs (to avoid caching partial reads)
        if not kwargs:
            self._cache[cache_key] = df
            logger.info("Loaded and cached dataset: %s", filepath.name)

        return df.copy() if copy else df

    def _resolve_path(self, asset: str, timeframe: str) -> Path:
        """Build the expected file path for *asset* and *timeframe*.

        Parameters
        ----------
        asset : str
            The asset name.
        timeframe : str
            The timeframe string.

        Returns
        -------
        pathlib.Path
            The full path to the expected CSV file.
        """
        return self.raw_dir / f"{asset}_{timeframe}.csv"

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def clear_cache(self) -> None:
        """Clear all cached DataFrames.

        After calling this method, the next :meth:`load` call for any
        dataset will re-read the file from disk.
        """
        self._cache.clear()
        logger.info("Cache cleared.")

    def cache_info(self) -> dict[str, int]:
        """Return a summary of the cache and index state.

        Returns
        -------
        dict
            A dictionary with keys:

            - ``"cached_datasets"``: number of DataFrames currently cached.
            - ``"total_assets"``: number of unique assets discovered.
            - ``"total_datasets"``: total number of (asset, timeframe)
              pairs discovered.
        """
        return {
            "cached_datasets": len(self._cache),
            "total_assets": len(self._index),
            "total_datasets": sum(len(tfs) for tfs in self._index.values()),
        }

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        info = self.cache_info()
        return (
            f"DatasetManager(raw_dir={self.raw_dir!r}, "
            f"assets={info['total_assets']}, "
            f"datasets={info['total_datasets']}, "
            f"cached={info['cached_datasets']})"
        )
