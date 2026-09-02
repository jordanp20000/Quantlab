"""Core data management package for QuantLab.

This package provides utilities for discovering, validating, and caching
raw trading datasets, inspecting loaded DataFrames, classifying dataset
types, and planning analysis execution.
"""

from .analysis_planner import AnalysisPlanner, ExecutionPlan
from .capability_detection import CapabilityDetector, CapabilityResult
from .config_loader import load_config
from .data_inspector import DataInspector, InspectionResult
from .dataset_classifier import ClassificationResult, DatasetClassifier
from .dataset_manager import DatasetManager
from .logging_utils import configure_logging
from .pipeline import AnalysisBundle, build_analysis_bundle

__all__ = [
    "AnalysisBundle",
    "AnalysisPlanner",
    "CapabilityDetector",
    "CapabilityResult",
    "ClassificationResult",
    "DataInspector",
    "DatasetClassifier",
    "DatasetManager",
    "ExecutionPlan",
    "InspectionResult",
    "build_analysis_bundle",
    "configure_logging",
    "load_config",
]
