"""Central math engine for QuantLab.

This module provides the :class:`MathEngine` class, which coordinates
every mathematical module in the :mod:`math_engine` package.  It
automatically registers available mathematical modules, exposes
``run()``, ``run_selected()``, ``summary()``, and ``results()``
methods, executes only analyses appropriate for the supplied dataset,
catches and reports errors without stopping the pipeline, and returns
standardized :class:`MathResult` objects.

Typical usage::

    from math_engine import MathEngine

    engine = MathEngine(df)
    results = engine.run()
    print(engine.summary())
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .result import MathResult

logger = logging.getLogger(__name__)


class MathEngine:
    """Central coordinator for all mathematical analysis modules.

    The :class:`MathEngine` automatically discovers and registers
    available mathematical modules from the :mod:`math_engine` package.
    Each module is expected to expose a ``run(df)`` function that
    returns a list of :class:`MathResult` objects.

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
    _results : dict
        Mapping from analysis name to :class:`MathResult`.
    errors : list of str
        Errors encountered during execution.
    """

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
        self._results: dict[str, MathResult] = {}
        self.errors: list[str] = []
        self._register_modules()

    # ------------------------------------------------------------------
    # Module registration
    # ------------------------------------------------------------------

    def _register_modules(self) -> None:
        """Automatically register available mathematical modules.

        Each module is expected to expose a ``run(df, columns, window)``
        function that returns a list of :class:`MathResult` objects.
        Modules that fail to import are silently skipped.
        """
        module_names = [
            "descriptive_statistics",
            "linear_algebra",
            "optimization",
            "probability_models",
            "stochastic",
            "information_theory",
            "spectral_analysis",
            "hypothesis_tests",
            "fractal_analysis",
            "math_utils",
        ]

        for name in module_names:
            try:
                module = __import__(
                    f"math_engine.{name}",
                    fromlist=[name],
                )
                self.modules[name] = module
                logger.info("Registered math module: %s", name)
            except ImportError as exc:
                self.errors.append(f"Failed to import module '{name}': {exc}")
                logger.warning("Failed to import math module '%s': %s", name, exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict[str, MathResult]:
        """Run all registered mathematical modules.

        Returns
        -------
        dict
            Mapping from analysis name to :class:`MathResult`.
        """
        logger.info("Running all math modules on %d column(s)", len(self.columns))

        for module_name, module in self.modules.items():
            try:
                if hasattr(module, "run"):
                    module_results = module.run(self.df, self.columns, self.window)
                    if isinstance(module_results, list):
                        for result in module_results:
                            if isinstance(result, MathResult):
                                self._results[result.analysis_name] = result
                    elif isinstance(module_results, MathResult):
                        self._results[module_results.analysis_name] = module_results
                else:
                    self.errors.append(f"Module '{module_name}' has no 'run' function.")
            except Exception as exc:
                self.errors.append(f"Error in module '{module_name}': {exc}")
                logger.warning("Error in math module '%s': %s", module_name, exc)

        return self._results

    def run_selected(self, module_names: list[str]) -> dict[str, MathResult]:
        """Run only the specified mathematical modules.

        Parameters
        ----------
        module_names : list of str
            The names of the modules to run.

        Returns
        -------
        dict
            Mapping from analysis name to :class:`MathResult`.
        """
        logger.info("Running selected math modules: %s", module_names)

        for name in module_names:
            module = self.modules.get(name)
            if module is None:
                self.errors.append(f"Module '{name}' is not registered.")
                continue

            try:
                if hasattr(module, "run"):
                    module_results = module.run(self.df, self.columns, self.window)
                    if isinstance(module_results, list):
                        for result in module_results:
                            if isinstance(result, MathResult):
                                self._results[result.analysis_name] = result
                    elif isinstance(module_results, MathResult):
                        self._results[module_results.analysis_name] = module_results
                else:
                    self.errors.append(f"Module '{name}' has no 'run' function.")
            except Exception as exc:
                self.errors.append(f"Error in module '{name}': {exc}")
                logger.warning("Error in math module '%s': %s", name, exc)

        return self._results

    def summary(self) -> dict[str, Any]:
        """Return a summary of all results.

        Returns
        -------
        dict
            A dictionary with result count, analysis names, and any
            errors encountered.
        """
        return {
            "total_analyses": len(self._results),
            "analysis_names": list(self._results.keys()),
            "errors": self.errors,
            "columns_analyzed": self.columns,
            "window": self.window,
        }

    def get_results(self) -> dict[str, MathResult]:
        """Return all results.

        If :meth:`run` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            Mapping from analysis name to :class:`MathResult`.
        """
        if not self._results:
            self.run()
        return self._results
