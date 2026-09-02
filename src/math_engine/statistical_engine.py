"""Statistical analysis engine for QuantLab.

This module provides the :class:`StatisticalEngine` class, which
orchestrates the reusable functions from :mod:`math_engine.statistics`
to perform a comprehensive statistical analysis of a DataFrame.

The engine can operate in two modes:

1. **Full analysis** — :meth:`StatisticalEngine.run` computes every
   available statistic regardless of the dataset type.
2. **Plan-driven analysis** — :meth:`StatisticalEngine.run_from_plan`
   accepts an :class:`~core.analysis_planner.ExecutionPlan` produced by
   :class:`~core.analysis_planner.AnalysisPlanner` and executes only
   the statistical analyses relevant to the engines in the plan.
   Non-statistical engines (e.g. ``"Liquidity"``, ``"Returns"``) that
   are handled by other modules are recorded as *skipped*.

A convenience function :func:`run_pipeline` ties the full workflow
together: classify → plan → execute statistical analysis.

Typical usage::

    from math_engine.statistical_engine import StatisticalEngine

    engine = StatisticalEngine(df, window=20)
    result = engine.run()
    print(result.summary)
    print(result.skewness)

    # Or driven by an AnalysisPlanner plan:
    from core.analysis_planner import AnalysisPlanner

    plan = AnalysisPlanner(df).plan()
    result = StatisticalEngine(df, window=20).run_from_plan(plan)
    print(result.executed_engines)
    print(result.skipped_engines)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .statistics import (
    autocorrelation,
    entropy,
    ewma,
    kurtosis,
    mean_absolute_deviation,
    rolling_quantile,
    rolling_variance,
    rolling_zscore,
    skewness,
)

if TYPE_CHECKING:
    from core.analysis_planner import ExecutionPlan

logger = logging.getLogger(__name__)


def _select_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return *df* restricted to *columns*, narrowed to a DataFrame.

    pandas 3.x types ``DataFrame.__getitem__`` as returning a
    ``Series | DataFrame`` union.  A list key always yields a DataFrame
    at runtime, so assert that here for the type checker.
    """
    selected = df[columns]
    if isinstance(selected, pd.DataFrame):
        return selected
    raise TypeError("Column selection did not return a DataFrame")


def _column(frame: pd.DataFrame, key: str) -> pd.Series:
    """Return ``frame[key]`` narrowed to a Series (see :func:`_select_numeric`)."""
    col = frame[key]
    if isinstance(col, pd.Series):
        return col
    raise TypeError(f"Column {key!r} selection did not return a Series")


# ---------------------------------------------------------------------------
# Engine → analysis mapping
# ---------------------------------------------------------------------------

# Maps each analysis-engine name (as produced by AnalysisPlanner) to the
# set of statistical analyses that the StatisticalEngine should run for
# that engine.  Engines not listed here are considered *non-statistical*
# and are handled by other modules (e.g. ``metrics.py``,
# ``execution.py``).
_ENGINE_ANALYSIS_MAP: dict[str, list[str]] = {
    "Statistics": [
        "summary",
        "skewness",
        "kurtosis",
        "mad",
        "entropy",
        "rolling_zscore",
        "rolling_variance",
        "rolling_quantile",
        "ewma",
    ],
    "Risk": [
        "rolling_variance",
        "rolling_zscore",
    ],
    "Probability": [
        "skewness",
        "kurtosis",
        "entropy",
    ],
    "Prediction": [
        "rolling_quantile",
        "autocorrelation",
    ],
    "Correlation": [
        "correlation_matrix",
        "covariance_matrix",
    ],
    "Trend": [
        "ewma",
        "rolling_zscore",
    ],
    "Stationarity": [
        "autocorrelation",
    ],
    "Forecasting": [
        "rolling_quantile",
        "autocorrelation",
    ],
    "Valuation": [
        "summary",
        "skewness",
        "kurtosis",
    ],
    "Cross-Sectional Analysis": [
        "correlation_matrix",
        "covariance_matrix",
    ],
}

# Engines that are handled by other modules and should be skipped by
# the StatisticalEngine.
_NON_STATISTICAL_ENGINES: frozenset[str] = frozenset(
    {
        "Liquidity",
        "Execution",
        "Microstructure",
        "Returns",
    }
)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class StatisticalResult:
    """Structured result of a :meth:`StatisticalEngine.run` call.

    All fields are plain pandas / numpy objects so that the result can
    be easily serialized, logged, or inspected programmatically.

    Attributes
    ----------
    summary : pandas.DataFrame
        Descriptive statistics (count, mean, std, min, quartiles, max)
        for each numeric column, transposed so each row is a column.
    rolling_zscore : pandas.DataFrame
        Rolling z-scores for each numeric column.
    ewma : pandas.DataFrame
        Exponentially weighted moving averages for each numeric column.
    rolling_variance : pandas.DataFrame
        Rolling variance for each numeric column.
    rolling_quantile : pandas.DataFrame
        Rolling median (0.5 quantile) for each numeric column.
    skewness : dict
        Mapping from column name to scalar skewness.
    kurtosis : dict
        Mapping from column name to scalar kurtosis.
    mad : dict
        Mapping from column name to scalar mean absolute deviation.
    entropy : dict
        Mapping from column name to scalar Shannon entropy.
    autocorrelation : dict
        Mapping from column name to lag-1 autocorrelation.
    correlation_matrix : pandas.DataFrame
        Pearson correlation matrix between all numeric columns.
    covariance_matrix : pandas.DataFrame
        Covariance matrix between all numeric columns.
    executed_engines : list of str
        The analysis engines that were executed by the StatisticalEngine.
    skipped_engines : list of str
        The analysis engines that were skipped (non-statistical, handled
        by other modules).
    notes : list of str
        Human-readable notes about the analysis (e.g. skipped columns).
    """

    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_zscore: pd.DataFrame = field(default_factory=pd.DataFrame)
    ewma: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_variance: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_quantile: pd.DataFrame = field(default_factory=pd.DataFrame)
    skewness: dict[str, float] = field(default_factory=dict)
    kurtosis: dict[str, float] = field(default_factory=dict)
    mad: dict[str, float] = field(default_factory=dict)
    entropy: dict[str, float] = field(default_factory=dict)
    autocorrelation: dict[str, float] = field(default_factory=dict)
    correlation_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    covariance_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    executed_engines: list[str] = field(default_factory=list)
    skipped_engines: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        DataFrames are converted to nested dictionaries so that the
        entire result is JSON-serializable.

        Returns
        -------
        dict
            A dictionary representation of the statistical result.
        """
        return {
            "summary": self.summary.to_dict(),
            "rolling_zscore": self.rolling_zscore.to_dict(),
            "ewma": self.ewma.to_dict(),
            "rolling_variance": self.rolling_variance.to_dict(),
            "rolling_quantile": self.rolling_quantile.to_dict(),
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "mad": self.mad,
            "entropy": self.entropy,
            "autocorrelation": self.autocorrelation,
            "correlation_matrix": self.correlation_matrix.to_dict(),
            "covariance_matrix": self.covariance_matrix.to_dict(),
            "executed_engines": self.executed_engines,
            "skipped_engines": self.skipped_engines,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class StatisticalEngine:
    """Run a comprehensive statistical analysis on a DataFrame.

    The engine selects all numeric columns from the DataFrame and
    computes a suite of statistical measures using the reusable
    functions from :mod:`math_engine.statistics`.

    The engine can be driven by an :class:`~core.analysis_planner.ExecutionPlan`
    (via :meth:`run_from_plan`) to execute only the analyses relevant to
    the engines in the plan, or it can run all statistics at once (via
    :meth:`run`).

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to analyse.
    window : int, optional
        Rolling window size for rolling statistics, by default 20.
    min_periods : int, optional
        Minimum number of observations in each rolling window.  If
        ``None`` (the default), defaults to *window*.
    columns : list of str, optional
        Specific numeric columns to analyse.  If ``None`` (the
        default), all numeric columns are used.

    Attributes
    ----------
    df : pandas.DataFrame
        The DataFrame being analyzed.
    window : int
        The rolling window size.
    min_periods : int or None
        The minimum periods for rolling calculations.
    columns : list of str
        The numeric columns selected for analysis.

    Examples
    --------
    >>> from math_engine.statistical_engine import StatisticalEngine
    >>> engine = StatisticalEngine(df, window=20)
    >>> result = engine.run()
    >>> result.summary
    ...
    >>> result.skewness
    {'midpoint': 0.12, 'spread': -0.05, ...}
    """

    def __init__(
        self,
        df: pd.DataFrame,
        window: int = 20,
        min_periods: int | None = None,
        columns: list[str] | None = None,
    ) -> None:
        self.df: pd.DataFrame = df
        self.window: int = window
        self.min_periods: int | None = min_periods

        if columns is not None:
            self.columns: list[str] = [c for c in columns if c in df.columns]
        else:
            self.columns = df.select_dtypes(include="number").columns.tolist()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> StatisticalResult:
        """Execute the full statistical analysis pipeline.

        Computes every available statistic regardless of the dataset
        type.  Use :meth:`run_from_plan` to selectively execute only
        the analyses relevant to a specific :class:`ExecutionPlan`.

        Returns
        -------
        StatisticalResult
            A structured result containing all computed statistics.
        """
        logger.info(
            "Running full statistical analysis on %d column(s) with window=%d",
            len(self.columns),
            self.window,
        )

        if not self.columns:
            return StatisticalResult(
                executed_engines=list(_ENGINE_ANALYSIS_MAP.keys()),
                notes=["No numeric columns found for analysis."],
            )

        numeric_df = _select_numeric(self.df, self.columns)

        # --- Descriptive statistics ---------------------------------------
        summary = numeric_df.describe().T

        # --- Rolling statistics -------------------------------------------
        rolling_zscore_df = pd.DataFrame(
            {
                col: rolling_zscore(
                    _column(numeric_df, col),
                    window=self.window,
                    min_periods=self.min_periods,
                )
                for col in self.columns
            }
        )

        ewma_df = pd.DataFrame(
            {
                col: ewma(
                    _column(numeric_df, col),
                    span=self.window,
                )
                for col in self.columns
            }
        )

        rolling_var_df = pd.DataFrame(
            {
                col: rolling_variance(
                    _column(numeric_df, col),
                    window=self.window,
                    min_periods=self.min_periods,
                )
                for col in self.columns
            }
        )

        rolling_q_df = pd.DataFrame(
            {
                col: rolling_quantile(
                    _column(numeric_df, col),
                    quantile=0.5,
                    window=self.window,
                    min_periods=self.min_periods,
                )
                for col in self.columns
            }
        )

        # --- Distribution shape -------------------------------------------
        skew_dict: dict[str, float] = {}
        kurt_dict: dict[str, float] = {}
        mad_dict: dict[str, float] = {}
        entropy_dict: dict[str, float] = {}
        autocorr_dict: dict[str, float] = {}

        for col in self.columns:
            s = _column(numeric_df, col)
            skew_dict[col] = float(skewness(s))
            kurt_dict[col] = float(kurtosis(s))
            mad_dict[col] = float(mean_absolute_deviation(s))
            entropy_dict[col] = entropy(s)
            autocorr_dict[col] = autocorrelation(s, lag=1)

        # --- Correlation and covariance matrices --------------------------
        # A constant column has zero standard deviation, which makes numpy's
        # corrcoef divide by zero.  Suppress that RuntimeWarning: the NaN
        # correlations it produces are the correct outcome.
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation_matrix = numeric_df.corr()
        covariance_matrix = numeric_df.cov()

        return StatisticalResult(
            summary=summary,
            rolling_zscore=rolling_zscore_df,
            ewma=ewma_df,
            rolling_variance=rolling_var_df,
            rolling_quantile=rolling_q_df,
            skewness=skew_dict,
            kurtosis=kurt_dict,
            mad=mad_dict,
            entropy=entropy_dict,
            autocorrelation=autocorr_dict,
            correlation_matrix=correlation_matrix,
            covariance_matrix=covariance_matrix,
            executed_engines=list(_ENGINE_ANALYSIS_MAP.keys()),
        )

    def run_from_plan(self, plan: ExecutionPlan) -> StatisticalResult:
        """Execute statistical analyses based on an :class:`ExecutionPlan`.

        This method inspects the engines in *plan* and runs only the
        statistical analyses that correspond to those engines.  Engines
        that are not statistical (e.g. ``"Liquidity"``, ``"Returns"``)
        are recorded in ``skipped_engines`` and are not executed — they
        are handled by other modules such as :mod:`metrics` or
        :mod:`execution`.

        Parameters
        ----------
        plan : ExecutionPlan
            The execution plan produced by
            :class:`~core.analysis_planner.AnalysisPlanner`.

        Returns
        -------
        StatisticalResult
            A structured result containing only the analyses that were
            requested by the plan, along with ``executed_engines`` and
            ``skipped_engines`` lists.
        """
        # --- Determine which analyses to run ------------------------------
        needed_analyses: set[str] = set()
        executed_engines: list[str] = []
        skipped_engines: list[str] = []

        for engine in plan.engines:
            if engine in _ENGINE_ANALYSIS_MAP:
                needed_analyses.update(_ENGINE_ANALYSIS_MAP[engine])
                executed_engines.append(engine)
            else:
                skipped_engines.append(engine)

        logger.info(
            "Running plan-driven statistical analysis: executed=%s, skipped=%s",
            executed_engines,
            skipped_engines,
        )

        # --- Initialise result --------------------------------------------
        result = StatisticalResult(
            executed_engines=executed_engines,
            skipped_engines=skipped_engines,
        )

        if not self.columns:
            result.notes = ["No numeric columns found for analysis."]
            return result

        numeric_df = _select_numeric(self.df, self.columns)

        # --- Run only the needed analyses ---------------------------------
        if "summary" in needed_analyses:
            result.summary = numeric_df.describe().T

        if "rolling_zscore" in needed_analyses:
            result.rolling_zscore = pd.DataFrame(
                {
                    col: rolling_zscore(
                        _column(numeric_df, col),
                        window=self.window,
                        min_periods=self.min_periods,
                    )
                    for col in self.columns
                }
            )

        if "ewma" in needed_analyses:
            result.ewma = pd.DataFrame(
                {
                    col: ewma(
                        _column(numeric_df, col),
                        span=self.window,
                    )
                    for col in self.columns
                }
            )

        if "rolling_variance" in needed_analyses:
            result.rolling_variance = pd.DataFrame(
                {
                    col: rolling_variance(
                        _column(numeric_df, col),
                        window=self.window,
                        min_periods=self.min_periods,
                    )
                    for col in self.columns
                }
            )

        if "rolling_quantile" in needed_analyses:
            result.rolling_quantile = pd.DataFrame(
                {
                    col: rolling_quantile(
                        _column(numeric_df, col),
                        quantile=0.5,
                        window=self.window,
                        min_periods=self.min_periods,
                    )
                    for col in self.columns
                }
            )

        if "skewness" in needed_analyses:
            for col in self.columns:
                result.skewness[col] = float(skewness(_column(numeric_df, col)))

        if "kurtosis" in needed_analyses:
            for col in self.columns:
                result.kurtosis[col] = float(kurtosis(_column(numeric_df, col)))

        if "mad" in needed_analyses:
            for col in self.columns:
                result.mad[col] = float(
                    mean_absolute_deviation(_column(numeric_df, col))
                )

        if "entropy" in needed_analyses:
            for col in self.columns:
                result.entropy[col] = entropy(_column(numeric_df, col))

        if "autocorrelation" in needed_analyses:
            for col in self.columns:
                result.autocorrelation[col] = autocorrelation(
                    _column(numeric_df, col), lag=1
                )

        if "correlation_matrix" in needed_analyses:
            # See run(): constant columns make corrcoef divide by zero.
            with np.errstate(invalid="ignore", divide="ignore"):
                result.correlation_matrix = numeric_df.corr()

        if "covariance_matrix" in needed_analyses:
            result.covariance_matrix = numeric_df.cov()

        return result


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


def run_pipeline(
    df: pd.DataFrame,
    window: int = 20,
    min_periods: int | None = None,
    columns: list[str] | None = None,
) -> StatisticalResult:
    """Run the full statistical analysis pipeline on a DataFrame.

    This convenience function ties together the :class:`AnalysisPlanner`
    and :class:`StatisticalEngine`:

    1. Classify the dataset and produce an :class:`ExecutionPlan`.
    2. Execute only the statistical analyses relevant to the plan's
       engines.

    Non-statistical engines (e.g. ``"Liquidity"``, ``"Returns"``) are
    skipped — they are handled by :mod:`metrics` and :mod:`execution`.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to analyse.
    window : int, optional
        Rolling window size for rolling statistics, by default 20.
    min_periods : int, optional
        Minimum number of observations in each rolling window.  If
        ``None`` (the default), defaults to *window*.
    columns : list of str, optional
        Specific numeric columns to analyse.  If ``None`` (the
        default), all numeric columns are used.

    Returns
    -------
    StatisticalResult
        A structured result containing the executed analyses, the
        engines that were executed and skipped, and an explanation.
    """
    # Lazy import to avoid a circular dependency at module load time.
    from core.analysis_planner import AnalysisPlanner

    planner = AnalysisPlanner(df)
    plan = planner.plan()

    engine = StatisticalEngine(df, window=window, min_periods=min_periods, columns=columns)
    result = engine.run_from_plan(plan)

    # Attach a human-readable explanation.
    result.notes.append(
        f"Dataset classified as '{plan.dataset_type}' "
        f"({plan.confidence:.1%} confidence). "
        f"Executed engines: {result.executed_engines}. "
        f"Skipped engines: {result.skipped_engines}."
    )

    return result
