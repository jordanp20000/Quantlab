"""Anomaly detection engine for QuantLab.

This module provides the :class:`AnomalyDetectionEngine` class, which
detects anomalies in a DataFrame using four methods:

- **Rolling Z-score** — flags observations that deviate from a rolling
  mean by more than a threshold number of standard deviations.
- **Isolation Forest** — an unsupervised ML algorithm that isolates
  anomalies by randomly partitioning the data.
- **Local Outlier Factor (LOF)** — detects local density-based
  anomalies.
- **Mahalanobis Distance** — measures the distance of each observation
  from the mean of the distribution, accounting for covariance.

Each anomaly is ranked and includes an explanation.

Typical usage::

    from research.anomaly_detection import AnomalyDetectionEngine

    engine = AnomalyDetectionEngine(df, columns=["price", "volume"])
    result = engine.run_all()
    print(engine.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, cast

import numpy as np
import pandas as pd
from pandas_utils import as_frame, as_series, scalar_float

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class AnomalyResult:
    """Structured result of an :meth:`AnomalyDetectionEngine.run_all` call.

    Attributes
    ----------
    anomalies : pandas.DataFrame
        A DataFrame of ranked anomalies with columns: ``index``,
        ``method``, ``score``, ``explanation``.
    rolling_zscore_anomalies : pandas.DataFrame
        Anomalies detected by the rolling z-score method.
    isolation_forest_anomalies : pandas.DataFrame
        Anomalies detected by the Isolation Forest method.
    lof_anomalies : pandas.DataFrame
        Anomalies detected by the Local Outlier Factor method.
    mahalanobis_anomalies : pandas.DataFrame
        Anomalies detected by the Mahalanobis Distance method.
    notes : list of str
        Human-readable notes about the analysis.
    """

    anomalies: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_zscore_anomalies: pd.DataFrame = field(default_factory=pd.DataFrame)
    isolation_forest_anomalies: pd.DataFrame = field(default_factory=pd.DataFrame)
    lof_anomalies: pd.DataFrame = field(default_factory=pd.DataFrame)
    mahalanobis_anomalies: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the anomaly result.
        """
        return {
            "anomalies": self.anomalies.to_dict(orient="records"),
            "rolling_zscore_anomalies": self.rolling_zscore_anomalies.to_dict(orient="records"),
            "isolation_forest_anomalies": self.isolation_forest_anomalies.to_dict(orient="records"),
            "lof_anomalies": self.lof_anomalies.to_dict(orient="records"),
            "mahalanobis_anomalies": self.mahalanobis_anomalies.to_dict(orient="records"),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class AnomalyDetectionEngine:
    """Detect anomalies in a DataFrame using multiple methods.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        The columns to analyze.  If ``None``, all numeric columns are
        used.
    window : int, optional
        Rolling window size for the z-score method, by default 20.
    zscore_threshold : float, optional
        The z-score threshold for flagging anomalies, by default 3.0.
    contamination : float, optional
        The expected proportion of anomalies for Isolation Forest and
        LOF, by default 0.1.

    Attributes
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str
        The columns being analyzed.
    window : int
        The rolling window size.
    zscore_threshold : float
        The z-score threshold.
    contamination : float
        The expected anomaly proportion.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        window: int = 20,
        zscore_threshold: float = 3.0,
        contamination: float = 0.1,
    ) -> None:
        self.df: pd.DataFrame = df
        self.window: int = window
        self.zscore_threshold: float = zscore_threshold
        self.contamination: float = contamination

        if columns is not None:
            self.columns: list[str] = [c for c in columns if c in df.columns]
        else:
            self.columns = df.select_dtypes(include="number").columns.tolist()

        self._result: AnomalyResult | None = None

    # ------------------------------------------------------------------
    # Individual detection methods
    # ------------------------------------------------------------------

    def _detect_rolling_zscore(self) -> pd.DataFrame:
        """Detect anomalies using rolling z-score.

        Returns
        -------
        pandas.DataFrame
            A DataFrame of anomalies with columns: ``index``, ``column``,
            ``zscore``, ``value``, ``explanation``.
        """
        if not self.columns:
            return pd.DataFrame()

        anomalies = []
        for col in self.columns:
            s = as_series(self.df[col])
            rolling_mean = s.rolling(window=self.window, min_periods=1).mean()
            rolling_std = s.rolling(window=self.window, min_periods=1).std()
            zscore = (s - rolling_mean) / rolling_std

            mask = (zscore.abs() > self.zscore_threshold).to_numpy(dtype=bool)
            for pos in np.where(mask)[0]:
                idx = s.index[pos]
                z = float(zscore.iloc[pos])
                anomalies.append(
                    {
                        "index": idx,
                        "column": col,
                        "zscore": z,
                        "value": float(s.iloc[pos]),
                        "explanation": (
                            f"Rolling z-score of {z:.2f} exceeds "
                            f"threshold {self.zscore_threshold} for "
                            f"column '{col}'."
                        ),
                    }
                )

        return pd.DataFrame(anomalies)

    def _detect_isolation_forest(self) -> pd.DataFrame:
        """Detect anomalies using Isolation Forest.

        Returns
        -------
        pandas.DataFrame
            A DataFrame of anomalies with columns: ``index``, ``score``,
            ``explanation``.
        """
        if not self.columns:
            return pd.DataFrame()

        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            logger.warning("scikit-learn not available; Isolation Forest skipped.")
            return pd.DataFrame()

        data = self.df[self.columns].dropna()
        if len(data) < 2:
            return pd.DataFrame()

        iso_forest = IsolationForest(
            contamination=cast("Any", self.contamination),
            random_state=42,
        )
        labels = iso_forest.fit_predict(data)
        scores = iso_forest.decision_function(data)

        anomalies = []
        for _i, (idx, label, score) in enumerate(zip(data.index, labels, scores, strict=False)):
            if label == -1:  # -1 indicates anomaly
                anomalies.append(
                    {
                        "index": idx,
                        "score": float(score),
                        "explanation": (
                            f"Isolation Forest flagged this observation "
                            f"(anomaly score={score:.4f})."
                        ),
                    }
                )

        return pd.DataFrame(anomalies)

    def _detect_lof(self) -> pd.DataFrame:
        """Detect anomalies using Local Outlier Factor.

        Returns
        -------
        pandas.DataFrame
            A DataFrame of anomalies with columns: ``index``, ``score``,
            ``explanation``.
        """
        if not self.columns:
            return pd.DataFrame()

        try:
            from sklearn.neighbors import LocalOutlierFactor
        except ImportError:
            logger.warning("scikit-learn not available; LOF skipped.")
            return pd.DataFrame()

        data = self.df[self.columns].dropna()
        if len(data) < 2:
            return pd.DataFrame()

        n_neighbors = min(20, len(data) - 1)
        lof = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=cast("Any", self.contamination),
        )
        labels = lof.fit_predict(data)
        scores = lof.negative_outlier_factor_

        anomalies = []
        for idx, label, score in zip(data.index, labels, scores, strict=False):
            if label == -1:
                anomalies.append(
                    {
                        "index": idx,
                        "score": float(score),
                        "explanation": (
                            f"Local Outlier Factor flagged this "
                            f"observation (LOF score={score:.4f})."
                        ),
                    }
                )

        return pd.DataFrame(anomalies)

    def _detect_mahalanobis(self) -> pd.DataFrame:
        """Detect anomalies using Mahalanobis Distance.

        Returns
        -------
        pandas.DataFrame
            A DataFrame of anomalies with columns: ``index``,
            ``distance``, ``explanation``.
        """
        if not self.columns:
            return pd.DataFrame()

        data = as_frame(self.df[self.columns].dropna())
        if len(data) < 2:
            return pd.DataFrame()

        # Compute the covariance matrix and its inverse
        cov = data.cov()
        try:
            cov_inv = np.linalg.inv(cov.values)
        except np.linalg.LinAlgError:
            # Singular matrix — use pseudo-inverse
            cov_inv = np.linalg.pinv(cov.values)

        mean = data.mean().values
        diff = data.values - mean
        # Mahalanobis distance: sqrt((x - mean)^T * cov_inv * (x - mean))
        # Floating-point error in the matrix inversion can produce tiny
        # negative values; clip them to zero before the square root.
        squared = np.sum((diff @ cov_inv) * diff, axis=1)
        distances = np.sqrt(np.clip(squared, 0.0, None))

        # Use the chi-square distribution to determine the threshold
        try:
            from scipy import stats

            threshold = stats.chi2.ppf(1 - 0.001, df=len(self.columns)) ** 0.5
        except ImportError:
            logger.warning(
                "scipy not available; using fallback threshold for Mahalanobis distance."
            )
            # Fallback: use a simple threshold based on the number
            # of standard deviations (3-sigma rule per dimension)
            threshold = 3.0 * np.sqrt(len(self.columns))

        anomalies = []
        for idx, dist in zip(data.index, distances, strict=False):
            if dist > threshold:
                anomalies.append(
                    {
                        "index": idx,
                        "distance": float(dist),
                        "explanation": (
                            f"Mahalanobis distance of {dist:.4f} exceeds threshold {threshold:.4f}."
                        ),
                    }
                )

        return pd.DataFrame(anomalies)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> AnomalyResult:
        """Run all anomaly detection methods and return ranked results.

        Returns
        -------
        AnomalyResult
            A structured result containing anomalies from all methods,
            ranked by severity.
        """
        logger.info(
            "Running anomaly detection on %d column(s) with window=%d",
            len(self.columns),
            self.window,
        )

        if not self.columns:
            return AnomalyResult(
                notes=["No numeric columns found for anomaly detection."],
            )

        # --- Run each method --------------------------------------------
        zscore_anomalies = self._detect_rolling_zscore()
        iso_anomalies = self._detect_isolation_forest()
        lof_anomalies = self._detect_lof()
        mahalanobis_anomalies = self._detect_mahalanobis()

        # --- Combine and rank -------------------------------------------
        all_anomalies = []

        for _, row in zscore_anomalies.iterrows():
            all_anomalies.append(
                {
                    "index": row["index"],
                    "method": "rolling_zscore",
                    "score": abs(row["zscore"]),
                    "explanation": row["explanation"],
                }
            )

        for _, row in iso_anomalies.iterrows():
            all_anomalies.append(
                {
                    "index": row["index"],
                    "method": "isolation_forest",
                    "score": abs(row["score"]),
                    "explanation": row["explanation"],
                }
            )

        for _, row in lof_anomalies.iterrows():
            all_anomalies.append(
                {
                    "index": row["index"],
                    "method": "local_outlier_factor",
                    "score": abs(row["score"]),
                    "explanation": row["explanation"],
                }
            )

        for _, row in mahalanobis_anomalies.iterrows():
            all_anomalies.append(
                {
                    "index": row["index"],
                    "method": "mahalanobis_distance",
                    "score": scalar_float(row["distance"]),
                    "explanation": row["explanation"],
                }
            )

        if all_anomalies:
            combined = pd.DataFrame(all_anomalies)
            combined = combined.sort_values("score", ascending=False)
            combined = combined.reset_index(drop=True)
        else:
            combined = pd.DataFrame(columns=["index", "method", "score", "explanation"])

        result = AnomalyResult(
            anomalies=combined,
            rolling_zscore_anomalies=zscore_anomalies,
            isolation_forest_anomalies=iso_anomalies,
            lof_anomalies=lof_anomalies,
            mahalanobis_anomalies=mahalanobis_anomalies,
        )
        self._result = result
        return result

    def summary(self) -> dict[str, Any]:
        """Return a summary of the anomaly detection results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with anomaly counts per method and total.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return {
            "total_anomalies": len(self._result.anomalies),
            "rolling_zscore_count": len(self._result.rolling_zscore_anomalies),
            "isolation_forest_count": len(self._result.isolation_forest_anomalies),
            "lof_count": len(self._result.lof_anomalies),
            "mahalanobis_count": len(self._result.mahalanobis_anomalies),
            "top_anomalies": self._result.anomalies.head(10).to_dict(orient="records"),
            "notes": self._result.notes,
        }

    def results(self) -> AnomalyResult:
        """Return the full anomaly detection results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        AnomalyResult
            The full structured result.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return self._result
