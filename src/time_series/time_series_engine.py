"""Central time-series analysis engine for QuantLab.

This module provides the :class:`TimeSeriesEngine` class, which coordinates
all time-series analyses in the :mod:`time_series` package.  It
automatically registers available analysis modules, exposes
``run()``, ``run_selected()``, ``summary()``, and ``results()``
methods, executes only analyses appropriate for the supplied dataset,
catches and reports errors without stopping the pipeline, and returns
standardized :class:`~math_engine.result.MathResult` objects.

The engine automatically detects which analyses are appropriate for the
supplied dataset and gracefully skips unsupported analyses.  For
example:

- **Cross-correlation** requires at least two numeric columns.
- **Stationarity tests** require at least 20 data points.
- **Forecasting** requires enough data for training and prediction.
- **Regime detection** requires a minimum series length.

Typical usage::

    from time_series import TimeSeriesEngine

    engine = TimeSeriesEngine(df, columns=["price"], window=20)
    result = engine.run()
    print(engine.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, ClassVar

import pandas as pd

from math_engine.result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class TimeSeriesResult:
    """Structured result of a :meth:`TimeSeriesEngine.run` call.

    All fields are dictionaries mapping analysis names to
    :class:`~math_engine.result.MathResult` objects, or lists of
    strings for tracking execution metadata.

    Attributes
    ----------
    trend_results : dict
        Mapping from analysis name to :class:`MathResult` for trend
        analyses.
    stationarity_results : dict
        Mapping from analysis name to :class:`MathResult` for
        stationarity analyses.
    forecasting_results : dict
        Mapping from analysis name to :class:`MathResult` for
        forecasting analyses.
    regime_results : dict
        Mapping from analysis name to :class:`MathResult` for regime
        detection analyses.
    executed_analyses : list of str
        The names of analyses that were executed.
    skipped_analyses : list of str
        The names of analyses that were skipped (with reasons).
    notes : list of str
        Human-readable notes about the analysis.
    """

    trend_results: dict[str, MathResult] = field(default_factory=dict)
    stationarity_results: dict[str, MathResult] = field(default_factory=dict)
    forecasting_results: dict[str, MathResult] = field(default_factory=dict)
    regime_results: dict[str, MathResult] = field(default_factory=dict)
    executed_analyses: list[str] = field(default_factory=list)
    skipped_analyses: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the time-series result.
        """
        return {
            "trend_results": {k: v.to_dict() for k, v in self.trend_results.items()},
            "stationarity_results": {k: v.to_dict() for k, v in self.stationarity_results.items()},
            "forecasting_results": {k: v.to_dict() for k, v in self.forecasting_results.items()},
            "regime_results": {k: v.to_dict() for k, v in self.regime_results.items()},
            "executed_analyses": self.executed_analyses,
            "skipped_analyses": self.skipped_analyses,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class TimeSeriesEngine:
    """Central coordinator for all time-series analysis modules.

    The :class:`TimeSeriesEngine` automatically discovers and registers
    available time-series analysis modules.  Each module is expected to
    expose a ``run(df, columns, window)`` function that returns a list of
    :class:`~math_engine.result.MathResult` objects.

    The engine automatically detects which analyses are appropriate for
    the supplied dataset and gracefully skips unsupported analyses.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data to analyze.
    columns : list of str, optional
        Specific columns to analyze.  If ``None``, all numeric columns
        are used.
    window : int, optional
        Default rolling window size for time-series analyses, by
        default 20.

    Attributes
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str
        The columns being analyzed.
    window : int
        The default rolling window size.
    modules : dict
        Mapping from module name to the module object.
    _results : TimeSeriesResult
        The accumulated results.
    errors : list of str
        Errors encountered during execution.
    """

    # Minimum data points required for each analysis category
    _MIN_POINTS: ClassVar[dict[str, int]] = {
        "trend_analysis": 3,
        "stationarity": 20,
        "forecasting": 10,
        "regime_detection": 20,
    }

    def __init__(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        window: int = 20,
    ) -> None:
        self.df: pd.DataFrame = df
        self.window: int = window

        if columns is not None:
            self.columns: list[str] = [c for c in columns if c in df.columns]
        else:
            self.columns = df.select_dtypes(include="number").columns.tolist()

        self.modules: dict[str, Any] = {}
        self._results: TimeSeriesResult = TimeSeriesResult()
        self.errors: list[str] = []
        self._register_modules()

    # ------------------------------------------------------------------
    # Module registration
    # ------------------------------------------------------------------

    def _register_modules(self) -> None:
        """Automatically register available time-series analysis modules.

        Each module is expected to expose a ``run(df, columns, window)``
        function that returns a list of :class:`MathResult` objects.
        Modules that fail to import are silently skipped.
        """
        module_names = [
            "trend_analysis",
            "stationarity",
            "forecasting_tools",
            "regime_detection",
        ]

        for name in module_names:
            try:
                module = __import__(
                    f"time_series.{name}",
                    fromlist=[name],
                )
                self.modules[name] = module
                logger.info("Registered time-series module: %s", name)
            except ImportError as exc:
                self.errors.append(f"Failed to import module '{name}': {exc}")
                logger.warning(
                    "Failed to import time-series module '%s': %s",
                    name,
                    exc,
                )

    # ------------------------------------------------------------------
    # Auto-detection
    # ------------------------------------------------------------------

    def _detect_appropriate_analyses(self) -> dict[str, bool]:
        """Detect which analyses are appropriate for the supplied dataset.

        Returns
        -------
        dict
            Mapping from module name to a boolean indicating whether
            the analysis is appropriate.
        """
        appropriate: dict[str, bool] = {}

        # Check for numeric columns
        if not self.columns:
            for name in self.modules:
                appropriate[name] = False
            self._results.notes.append(
                "No numeric columns found; all time-series analyses skipped."
            )
            return appropriate

        # Check minimum data points
        min_n = min(self._MIN_POINTS.values())
        max_series_len = 0
        for col in self.columns:
            if col in self.df.columns:
                series_len = len(self.df[col].dropna())
                max_series_len = max(max_series_len, series_len)

        if max_series_len < min_n:
            for name in self.modules:
                appropriate[name] = False
            self._results.notes.append(
                f"Insufficient data points ({max_series_len} < {min_n}); "
                f"all time-series analyses skipped."
            )
            return appropriate

        # Per-module checks
        for name in self.modules:
            min_points = self._MIN_POINTS.get(name, 10)
            if max_series_len < min_points:
                appropriate[name] = False
                self._results.skipped_analyses.append(
                    f"{name}: insufficient data ({max_series_len} < {min_points} required)"
                )
            else:
                appropriate[name] = True

        # Cross-correlation requires at least 2 columns
        if "trend_analysis" in appropriate and not appropriate["trend_analysis"]:
            pass  # Already skipped
        elif len(self.columns) < 2:
            # Cross-correlation will be skipped within the module itself
            self._results.notes.append(
                "Only one numeric column; cross-correlation will be skipped."
            )

        return appropriate

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> TimeSeriesResult:
        """Run all appropriate time-series analyses.

        Automatically detects which analyses are appropriate for the
        supplied dataset and gracefully skips unsupported analyses.

        Returns
        -------
        TimeSeriesResult
            A structured result containing all computed analyses,
            executed/skipped analysis lists, and notes.
        """
        logger.info(
            "Running all time-series modules on %d column(s) with window=%d",
            len(self.columns),
            self.window,
        )

        appropriate = self._detect_appropriate_analyses()

        for module_name, module in self.modules.items():
            if not appropriate.get(module_name, False):
                continue

            try:
                if hasattr(module, "run"):
                    module_results = module.run(self.df, self.columns, self.window)
                    if isinstance(module_results, list):
                        for result in module_results:
                            if isinstance(result, MathResult):
                                self._store_result(module_name, result)
                    elif isinstance(module_results, MathResult):
                        self._store_result(module_name, module_results)
                else:
                    self.errors.append(f"Module '{module_name}' has no 'run' function.")
            except Exception as exc:
                self.errors.append(f"Error in module '{module_name}': {exc}")
                logger.warning(
                    "Error in time-series module '%s': %s",
                    module_name,
                    exc,
                )

        return self._results

    def run_selected(self, module_names: list[str]) -> TimeSeriesResult:
        """Run only the specified time-series analysis modules.

        Parameters
        ----------
        module_names : list of str
            The names of the modules to run (e.g.
            ``["trend_analysis", "stationarity"]``).

        Returns
        -------
        TimeSeriesResult
            A structured result containing the executed analyses.
        """
        logger.info("Running selected time-series modules: %s", module_names)

        for name in module_names:
            module = self.modules.get(name)
            if module is None:
                self.errors.append(f"Module '{name}' is not registered.")
                self._results.skipped_analyses.append(f"{name}: module not registered")
                continue

            # Check if the analysis is appropriate
            appropriate = self._detect_appropriate_analyses()
            if not appropriate.get(name, False):
                self._results.skipped_analyses.append(f"{name}: not appropriate for this dataset")
                continue

            try:
                if hasattr(module, "run"):
                    module_results = module.run(self.df, self.columns, self.window)
                    if isinstance(module_results, list):
                        for result in module_results:
                            if isinstance(result, MathResult):
                                self._store_result(name, result)
                    elif isinstance(module_results, MathResult):
                        self._store_result(name, module_results)
                else:
                    self.errors.append(f"Module '{name}' has no 'run' function.")
            except Exception as exc:
                self.errors.append(f"Error in module '{name}': {exc}")
                logger.warning("Error in time-series module '%s': %s", name, exc)

        return self._results

    def summary(self) -> dict[str, Any]:
        """Return a summary of all results.

        If :meth:`run` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with result counts, analysis names, executed
            and skipped analyses, and any errors encountered.
        """
        if not self._results.executed_analyses and not self._results.trend_results:
            self.run()

        return {
            "total_analyses": (
                len(self._results.trend_results)
                + len(self._results.stationarity_results)
                + len(self._results.forecasting_results)
                + len(self._results.regime_results)
            ),
            "trend_analyses": list(self._results.trend_results.keys()),
            "stationarity_analyses": list(self._results.stationarity_results.keys()),
            "forecasting_analyses": list(self._results.forecasting_results.keys()),
            "regime_analyses": list(self._results.regime_results.keys()),
            "executed_analyses": self._results.executed_analyses,
            "skipped_analyses": self._results.skipped_analyses,
            "errors": self.errors,
            "columns_analyzed": self.columns,
            "window": self.window,
            "notes": self._results.notes,
        }

    def results(self) -> TimeSeriesResult:
        """Return all results.

        If :meth:`run` has not been called yet, it will be called
        automatically.

        Returns
        -------
        TimeSeriesResult
            The full structured result.
        """
        if not self._results.executed_analyses and not self._results.trend_results:
            self.run()
        return self._results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _store_result(self, module_name: str, result: MathResult) -> None:
        """Store a MathResult in the appropriate category.

        Parameters
        ----------
        module_name : str
            The name of the module that produced the result.
        result : MathResult
            The result to store.
        """
        if module_name == "trend_analysis":
            self._results.trend_results[result.analysis_name] = result
        elif module_name == "stationarity":
            self._results.stationarity_results[result.analysis_name] = result
        elif module_name == "forecasting_tools":
            self._results.forecasting_results[result.analysis_name] = result
        elif module_name == "regime_detection":
            self._results.regime_results[result.analysis_name] = result
        else:
            # Fallback: store in trend_results
            self._results.trend_results[result.analysis_name] = result

        self._results.executed_analyses.append(result.analysis_name)
