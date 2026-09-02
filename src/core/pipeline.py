"""High-level orchestration helpers for QuantLab analyses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .analysis_planner import AnalysisPlanner
from .data_inspector import DataInspector
from .dataset_classifier import DatasetClassifier


@dataclass
class AnalysisBundle:
    """Container for the full analysis preparation workflow."""

    inspection: Any
    classification: Any
    plan: Any
    summary: dict[str, Any]


def build_analysis_bundle(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset",
) -> dict[str, Any]:
    """Build the inspection, classification, and planning results for a DataFrame."""
    inspection = DataInspector(df).inspect()
    classification = DatasetClassifier(df).classify()
    plan = AnalysisPlanner(df, classification=classification, inspection=inspection).plan()

    summary = {
        "dataset_name": dataset_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dataset_type": classification.dataset_type,
        "confidence": classification.confidence,
        "engines": plan.engines,
        "pre_processing": plan.pre_processing,
    }
    return {
        "inspection": inspection,
        "classification": classification,
        "plan": plan,
        "summary": summary,
    }
