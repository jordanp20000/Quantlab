"""Bare local QuantLab application entry point.

This script provides a lightweight desktop-style workflow for importing a CSV,
running the project's analytics pipeline, calculating liquidity/risk metrics,
exporting reports and charts, and printing a concise summary to the console.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

import pandas as pd


def resolve_project_root(start_path: str | Path | None = None) -> Path:
    """Resolve the repository root by walking upward from a given path."""
    candidate = Path(start_path or __file__).resolve()
    if candidate.is_file():
        candidate = candidate.parent

    for path in [candidate, *candidate.parents]:
        if (path / "config.json").is_file() and (path / "src").is_dir():
            return path

    return candidate


ROOT = resolve_project_root(__file__)
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import logging

from core.analysis_planner import AnalysisPlanner
from core.config_loader import load_config
from core.data_inspector import DataInspector, to_datetime_lenient
from pandas_utils import as_series, scalar_float
from core.dataset_classifier import DatasetClassifier
from core.logging_utils import configure_logging
from core.pipeline import build_analysis_bundle
from math_engine import MathEngine
from math_engine.probability_engine import ProbabilityEngine
from math_engine.risk_engine import RiskEngine
from math_engine.statistical_engine import StatisticalEngine
from metrics import (
    add_order_book_imbalance_column,
    add_returns_column,
    add_volume_imbalance_column,
    calculate_liquidity_score,
    calculate_rolling_spread,
    calculate_rolling_volatility,
    calculate_total_ask_liquidity,
    calculate_total_bid_liquidity,
    detect_market_regime,
)
from research import (
    AnomalyDetectionEngine,
    BacktestEngine,
    RecommendationEngine,
    ResearchReportGenerator,
    ScoringEngine,
    SignalEngine,
)
from time_series import TimeSeriesEngine
from upload import CSVUploader, UploadReport
from visualizations import plot_all_visualizations

CONFIG = load_config(ROOT / "config.json")
configure_logging(config=CONFIG, project_root=ROOT)

# Column candidates considered "price-like" when picking the series that
# returns/volatility are computed from. Dataset-agnostic: the first match
# present in the DataFrame wins, whatever the asset or filename.
_PRICE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "close", "midpoint", "price", "adj_close", "closing_price",
    "settle", "settlement",
)


_DATETIME_NAMES = frozenset({
    "system_time", "timestamp", "datetime", "date", "time",
    "date_time", "period", "dt", "trade_date", "trade_time",
    "observation_date", "calendar_date",
})


def ensure_time_ordered(df: pd.DataFrame) -> pd.DataFrame:
    """Return *df* with rows ordered by its datetime column (if any).

    Rolling, returns, and autocorrelation calculations are order
    dependent, so time-series data must be chronological before
    analysis.  If a recognized datetime column exists and is not
    already in ascending order, the rows are stably sorted by it and a
    notice is printed.  Data without a datetime column - or already
    ordered data - is returned unchanged.
    """
    datetime_col = next((c for c in df.columns if c in _DATETIME_NAMES), None)
    if datetime_col is None:
        return df

    series = df[datetime_col]
    if series.dropna().is_monotonic_increasing:
        return df

    ordered = (
        df.sort_values(datetime_col, kind="mergesort", na_position="last")
        .reset_index(drop=True)
    )
    print(
        f"Note: rows were not in chronological order by '{datetime_col}'; "
        "they have been sorted before analysis."
    )
    return ordered


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file for analysis, parsing common datetime columns.

    The function scans the loaded columns for any name in the set of
    well-known datetime identifiers (``system_time``, ``timestamp``,
    ``datetime``, ``date``, …) and converts matches to ``datetime64``.
    This keeps the loader dataset-agnostic — it works with any CSV that
    uses a conventional datetime column name.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    for col in df.columns:
        if str(col).lower() in _DATETIME_NAMES:
            df[col] = to_datetime_lenient(as_series(df[col]), errors="coerce")
    return ensure_time_ordered(df)


def get_safe_value(obj: Any, attr: str, default: Any = None) -> Any:
    """Safely read an attribute from an object without raising AttributeError."""
    return getattr(obj, attr, default) if obj is not None else default


def build_analysis_summary(df: pd.DataFrame, dataset_name: str = "dataset") -> dict[str, Any]:
    """Create a structured summary of inspection, classification, and planning."""
    inspection = DataInspector(df).inspect()
    classification = DatasetClassifier(df).classify()
    plan = AnalysisPlanner(df, classification=classification, inspection=inspection).plan()
    return {
        "dataset_name": dataset_name,
        "inspection": inspection,
        "classification": classification,
        "plan": plan,
    }


def run_research_pipeline(
    df: pd.DataFrame, dataset_name: str = "dataset", full_mode: bool = False
) -> dict[str, Any]:
    """Run the analysis pipeline and return a serializable summary.

    The default workflow exposes the standard analysis results required by the
    README: statistics, risk, probability, and the main report output. The
    deeper research stack is opt-in via ``full_mode`` and includes signals,
    scoring, recommendations, anomaly detection, and time-series analysis.
    """
    bundle = build_analysis_bundle(df, dataset_name=dataset_name)
    stats_engine = StatisticalEngine(df, window=CONFIG["analysis"]["default_window"])
    stat_result = stats_engine.run_from_plan(bundle["plan"])

    _PRICE_COLUMN_CANDIDATES: tuple[str, ...] = (
        "close", "midpoint", "price", "adj_close", "closing_price",
        "settle", "settlement",
    )

    returns = pd.Series(dtype=float)
    price_col = next(
        (c for c in _PRICE_COLUMN_CANDIDATES if c in df.columns), None
    )
    if price_col is not None:
        returns = as_series(df[price_col]).pct_change().dropna()

    prob_engine = ProbabilityEngine(returns)
    prob_result = prob_engine.run_all()
    risk_engine = RiskEngine(returns)
    risk_result = risk_engine.run_all()

    math_engine = MathEngine(df, window=CONFIG["analysis"]["default_window"])
    math_engine_result = math_engine.run()

    score = None
    signals: list[Any] = []
    recommendations: list[Any] = []
    anomaly_result = None
    ts_result = None
    backtest_result = None

    if full_mode:
        signal_engine = SignalEngine(
            df=df,
            statistical_result=stat_result,
            probability_result=prob_result,
            risk_result=risk_result,
            time_series_result=None,
            math_engine_result=math_engine_result,
        )
        signals = signal_engine.run_all()

        score_engine = ScoringEngine(
            df=df,
            statistical_result=stat_result,
            probability_result=prob_result,
            risk_result=risk_result,
        )
        score = score_engine.run_all()

        rec_engine = RecommendationEngine(
            df=df,
            statistical_result=stat_result,
            probability_result=prob_result,
            risk_result=risk_result,
            score=score,
        )
        recommendations = rec_engine.run_all()

        anomaly_engine = AnomalyDetectionEngine(df)
        anomaly_result = anomaly_engine.run_all()

        ts_engine = TimeSeriesEngine(df, window=CONFIG["analysis"]["default_window"])
        ts_result = ts_engine.run()
        signal_engine.time_series_result = ts_result
        signals = signal_engine.run_all()

        price_col = next((c for c in _PRICE_COLUMN_CANDIDATES if c in df.columns), None)
        if price_col is not None:
            window_short = max(2, min(10, len(df) // 20))
            window_long = max(3, min(30, len(df) // 10))
            if window_short < window_long:
                try:
                    backtest_engine = BacktestEngine(initial_cash=10_000.0)
                    backtest_result = backtest_engine.run(
                        df,
                        fast_window=window_short,
                        slow_window=window_long,
                        price_col=price_col,
                    )
                except Exception:
                    backtest_result = None

    report_generator = ResearchReportGenerator(
        df=df,
        statistical_result=stat_result,
        probability_result=prob_result,
        risk_result=risk_result,
        score=score,
        signals=signals,
        recommendations=recommendations,
        time_series_result=ts_result,
        math_engine_result=math_engine_result,
        dataset_metadata=bundle["summary"],
        backtest_result=backtest_result,
    )

    return {
        "bundle": bundle,
        "stat_result": stat_result,
        "prob_result": prob_result,
        "risk_result": risk_result,
        "signals": signals,
        "score": score,
        "recommendations": recommendations,
        "anomaly_result": anomaly_result,
        "ts_result": ts_result,
        "backtest_result": backtest_result,
        "math_engine_result": math_engine_result,
        "report_html": report_generator.generate(),
    }


def compute_liquidity_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a concise liquidity/risk summary from a DataFrame."""
    price_col = next(
        (c for c in _PRICE_COLUMN_CANDIDATES if c in df.columns), None
    )
    avg_price = (
        scalar_float(as_series(df[price_col]).mean())
        if price_col is not None else float("nan")
    )
    avg_spread = scalar_float(as_series(df["spread"]).mean()) if "spread" in df.columns else float("nan")

    liquidity_score = (
        scalar_float(as_series(df["liquidity_score"]).mean()) if "liquidity_score" in df.columns else float("nan")
    )
    volatility = (
        scalar_float(as_series(df["rolling_volatility"]).mean()) if "rolling_volatility" in df.columns else float("nan")
    )
    market_regime = (
        as_series(df["market_regime"]).iloc[-1] if "market_regime" in df.columns and not df.empty else None
    )
    var_series = as_series(df["returns"]) if "returns" in df.columns else pd.Series(dtype=float)
    return {
        "avg_price": avg_price,
        "avg_spread": avg_spread,
        "avg_liquidity_score": liquidity_score,
        "avg_rolling_volatility": volatility,
        "current_market_regime": market_regime,
        "returns_count": int(var_series.notna().sum()),
    }


def enrich_market_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with derived market-metric columns added.

    This wires the metric-adding convenience functions from
    :mod:`metrics` into the application pipeline. Every derived metric
    is **capability-gated**: it is only computed when the columns it
    needs are actually present, so order-book, OHLCV, and generic
    time-series datasets each get exactly the metrics they support and
    nothing raises on missing optional columns.

    Derived columns (when their inputs exist):

    * ``returns`` — needs a price-like column
    * ``volume_imbalance`` — needs ``buys``/``sells``
    * ``rolling_spread`` — needs ``spread``
    * ``rolling_volatility`` — needs a price-like column
    * ``total_bid_liquidity`` / ``total_ask_liquidity`` /
      ``order_book_imbalance`` — need the 15 bid/ask notional levels
    * ``liquidity_score`` — needs both liquidity totals and ``spread``
    * ``market_regime`` — needs ``liquidity_score`` and
      ``rolling_volatility``

    The input DataFrame is never modified, so the analysis engines
    always operate on the original uploaded columns — analysis results
    are unaffected by this enrichment.
    """
    enriched = df.copy()
    price_col = next(
        (c for c in _PRICE_COLUMN_CANDIDATES if c in enriched.columns), None
    )

    if price_col is not None:
        enriched = add_returns_column(enriched, price_col=price_col)
    if {"buys", "sells"}.issubset(enriched.columns):
        enriched = add_volume_imbalance_column(enriched)
    if "spread" in enriched.columns:
        enriched = calculate_rolling_spread(enriched)
    if price_col is not None:
        enriched = calculate_rolling_volatility(enriched, price_col=price_col)

    bid_levels = {f"bids_notional_{i}" for i in range(15)}
    ask_levels = {f"asks_notional_{i}" for i in range(15)}
    if bid_levels.issubset(enriched.columns) and ask_levels.issubset(enriched.columns):
        enriched = calculate_total_bid_liquidity(enriched)
        enriched = calculate_total_ask_liquidity(enriched)
        enriched = add_order_book_imbalance_column(enriched)
        if "spread" in enriched.columns:
            enriched = calculate_liquidity_score(enriched)
            if price_col is not None and "rolling_volatility" in enriched.columns:
                enriched = detect_market_regime(enriched)
    return enriched


def print_summary(
    df: pd.DataFrame,
    summary: dict[str, Any],
    research: dict[str, Any],
    metrics_df: pd.DataFrame | None = None,
) -> None:
    """Print a concise console summary for the user.

    ``metrics_df`` optionally provides an enriched frame (see
    :func:`enrich_market_metrics`) whose derived columns feed the
    liquidity/market snapshot. When omitted, the snapshot falls back to
    whatever derived columns are already present in ``df``.
    """
    print("\n=== QuantLab analysis complete ===")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print(f"Dataset type: {summary['classification'].dataset_type}")
    print(f"Confidence: {summary['classification'].confidence:.2%}")
    print(f"Planned engines: {', '.join(summary['plan'].engines)}")

    metrics_summary = compute_liquidity_metrics(
        df if metrics_df is None else metrics_df
    )
    print("\nLiquidity / market snapshot:")
    for key, value in metrics_summary.items():
        print(f"  - {key}: {value}")

    score = get_safe_value(research["score"], "overall_score", None)
    if score is not None:
        print(f"QuantLab score: {score:.1f}/100")

    risk_result = research["risk_result"]
    risk_drawdown = get_safe_value(risk_result, "max_drawdown", None)
    if risk_drawdown is not None:
        print(f"Max drawdown: {risk_drawdown:.4f}")

    prob_result = research["prob_result"]
    var_value = get_safe_value(prob_result, "var", None)
    cvar_value = get_safe_value(prob_result, "cvar", None)
    if var_value is not None and cvar_value is not None:
        print(f"VaR: {var_value:.6f} | CVaR: {cvar_value:.6f}")


def print_upload_report(report: UploadReport) -> None:
    """Print a clear inspection summary for an uploaded dataset.

    This mirrors the user-facing workflow requirements: filename, rows,
    columns, memory usage, datetime information, numeric columns, missing
    values, duplicate rows, detected dataset type, classification
    confidence, and recommended analyses.
    """
    print("\n" + "=" * 70)
    print("QuantLab - CSV Upload Inspection")
    print("=" * 70)
    print(f"Filename:        {report.filename}")
    print(f"Rows:            {report.rows}")
    print(f"Columns:         {report.n_columns} ({', '.join(report.columns)})")
    print(f"Memory usage:    {report.memory_usage_human} ({report.memory_usage_bytes} bytes)")
    print(f"File size:       {report.file_size_human} ({report.file_size_bytes} bytes)")
    print(f"Upload timestamp: {report.upload_timestamp}")
    print(f"Processing time:  {report.processing_time_seconds:.3f}s")

    print("\nColumn data types:")
    for col, dtype in report.dtype_summary.items():
        print(f"  - {col}: {dtype}")

    if report.datetime_columns:
        print("\nDatetime information:")
        for col, freq in report.datetime_columns.items():
            info = report.datetime_info.get(col, {})
            print(
                f"  - {col}: frequency={freq} "
                f"(range {info.get('min')} -> {info.get('max')}, "
                f"parse errors={info.get('parse_errors', 0)})"
            )
    else:
        print("\nDatetime information: none detected")

    print(f"\nNumeric columns:   {', '.join(report.numeric_columns) or 'none'}")
    print(f"Categorical columns: {', '.join(report.categorical_columns) or 'none'}")

    if report.missing_values:
        print("\nMissing values:")
        for col, count in report.missing_values.items():
            print(f"  - {col}: {count}")
    else:
        print("\nMissing values: none")

    print(f"Duplicate rows:    {report.duplicate_rows}")

    if report.invalid_values:
        print("\nInvalid values:")
        for col, count in report.invalid_values.items():
            print(f"  - {col}: {count}")

    print("\n" + "-" * 70)
    print("Dataset classification")
    print("-" * 70)
    print(f"Detected dataset type:   {report.dataset_type}")
    print(f"Classification confidence: {report.confidence:.1%}")
    print(f"Matched columns:         {', '.join(report.matched_columns) or 'none'}")

    print("\nRecommended analyses (available):")
    if report.recommended_analyses:
        for engine in report.recommended_analyses:
            print(f"  - {engine}")
    else:
        print("  (no analyses available)")
    if report.pre_processing:
        print(f"\nPre-processing steps: {', '.join(report.pre_processing)}")

    if report.issues:
        print(f"\nValidation findings ({len(report.issues)}):")
        for issue in report.issues:
            print(f"  [{issue.severity.upper():7}] ({issue.category}) {issue.message}")

    status = (
        "SUPPORTED - ready for analysis"
        if report.is_supported
        else "NOT SUPPORTED - analysis cannot proceed"
    )
    print(f"\nStatus: {status}")
    print("=" * 70)


def export_outputs(
    df: pd.DataFrame, research: dict[str, Any], output_dir: Path, dataset_name: str
) -> list[Path]:
    """Export metrics CSV, plots, and HTML report to disk."""
    logger = logging.getLogger(__name__)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{dataset_name}_metrics.csv"
    report_path = output_dir / f"{dataset_name}_report.html"
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(metrics_path, index=False)

    try:
        plot_all_visualizations(df, plots_dir=str(plots_dir))
    except Exception:
        logger.warning("Plot generation failed for %s", dataset_name, exc_info=True)

    try:
        report_html = research.get("report_html", "") or ""
        if not report_html:
            raise ValueError("No report HTML generated")
        Path(report_path).write_text(report_html, encoding="utf-8")
    except Exception:
        fallback_html = (
            "<!DOCTYPE html><html><body>"
            f"<h1>{dataset_name} analysis export</h1>"
            f"<p>Metrics file: {metrics_path.name}</p>"
            f"<p>Plots directory: {plots_dir.name}</p>"
            "</body></html>"
        )
        Path(report_path).write_text(fallback_html, encoding="utf-8")

    css_path = output_dir / "report.css"
    try:
        if "report.css" in Path(report_path).read_text(encoding="utf-8"):
            css_path.write_text(ResearchReportGenerator._style_css(), encoding="utf-8")
    except Exception:
        css_path.write_text(ResearchReportGenerator._style_css(), encoding="utf-8")

    return [metrics_path, report_path, plots_dir, css_path]


def print_project_status() -> None:
    """Print a concise local status summary for QuantLab."""
    print("\n=== QuantLab project status ===")
    print(f"Project root: {ROOT}")
    print(f"Source directory: {SRC}")
    print(f"Reports directory: {ROOT / 'reports'}")
    print(f"Data directory: {ROOT / 'data'}")
    print(f"Sample dataset: {(ROOT / 'data' / 'raw' / 'sample_ohlcv.csv').exists()}")
    print(f"Tests directory: {ROOT / 'tests'}")
    print(f"Output artifact count: {len(list((ROOT / 'reports').glob('*')))}")
    print("Status: ready")


def print_quick_start() -> None:
    """Print the quickest local commands for first-time use."""
    print("\n=== QuantLab quick start ===")
    print("1. Activate the virtual environment:")
    print("   .\\.venv\\Scripts\\Activate.ps1")
    print("   # or: source .venv/bin/activate")
    print("\n2. Run the sample dataset:")
    print("   python run_quantlab.py --csv data/raw/sample_ohlcv.csv --dataset-name sample")
    print("\n3. Run the upload workflow:")
    print("   python run_quantlab.py upload data/raw/sample_ohlcv.csv --dataset-name sample")
    print("\n4. Check the project status:")
    print("   python run_quantlab.py status")
    print("\n5. Use full research mode when supported:")
    print("   python run_quantlab.py --csv data/raw/sample_ohlcv.csv --dataset-name sample --full-mode")


def run_upload(args: argparse.Namespace) -> int:
    """Run the user-facing CSV upload workflow.

    This validates an uploaded CSV via :class:`CSVUploader`, prints a clear
    inspection report (dataset type, confidence, available analyses), and
    then feeds the in-memory DataFrame into the **existing** QuantLab
    analysis pipeline (build_analysis_summary + run_research_pipeline +
    export_outputs).  The uploaded file is never written to the repository.
    """
    csv_path = Path(args.file)
    output_dir = Path(args.output_dir)
    dataset_name = _sanitize_dataset_name(args.dataset_name)

    # Fail fast with a clear message when the file does not exist, instead
    # of reporting a confusing empty "unsupported dataset" later.
    if not csv_path.is_file():
        print(f"Error: file not found: {csv_path}")
        print("Check the path and try again (see --help for usage examples).")
        return 1

    # --- 1-4. Upload + validate + load into memory ------------------------
    uploader = CSVUploader(csv_path, dataset_name=dataset_name)
    report = uploader.validate()

    # --- 5-9. Display inspection summary ----------------------------------
    print_upload_report(report)

    # --- Unsupported / unreadable datasets: stop gracefully -------------
    if not report.is_supported or report.dataframe is None:
        print(f"\nCannot proceed with analysis for '{report.filename}' (dataset not supported).")
        return 1

    df = ensure_time_ordered(report.dataframe)

    # --- 10-11. Run the existing analysis pipeline on the uploaded data --
    # NOTE: this reuses the exact same pipeline as the local-dataset
    # workflow - build_analysis_summary -> run_research_pipeline.
    summary = build_analysis_summary(df, dataset_name=dataset_name)
    research = run_research_pipeline(df, dataset_name=dataset_name, full_mode=args.full_mode)

    # Enriched copy for the dashboard snapshot and metrics export; the
    # analysis engines above always see the original uploaded columns.
    metrics_df = enrich_market_metrics(df)
    print_summary(df, summary, research, metrics_df=metrics_df)

    # --- 13. Export the resulting report ---------------------------------
    exported = export_outputs(metrics_df, research, output_dir, dataset_name)
    print("\nExported artifacts:")
    for path in exported:
        print(f"  - {path}")

    return 0


def _sanitize_dataset_name(name: str) -> str:
    """Return a filesystem-safe version of *name* for output filenames.

    Keeps alphanumerics, dashes, underscores, and dots; every other
    character (including path separators such as ``/`` and ``\\``) is
    replaced with ``_``.  Leading dots are stripped so the result can
    never be a hidden file or a ``..`` traversal, and an empty result
    falls back to ``quantlab_dataset``.
    """
    cleaned = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    cleaned = cleaned.lstrip(".")
    return cleaned or "quantlab_dataset"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    epilog = (
        "examples:\n"
        '  python run_quantlab.py upload data/raw/sample_ohlcv.csv --dataset-name sample\n'
        "      Import a CSV: it is inspected and classified automatically, then only\n"
        "      the analyses its columns support are run (unsupported ones are skipped).\n\n"
        '  python run_quantlab.py --csv path/to/data.csv --dataset-name mydata --full-mode\n'
        "      Legacy workflow; --full-mode adds the deep research stack\n"
        "      (signals, scoring, recommendations, anomaly detection, time series).\n"
    )
    parser = argparse.ArgumentParser(
        description="Run the QuantLab analysis pipeline locally",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Backward-compatible top-level options (legacy default workflow:
    # ``quantlab --csv <file>`` continues to work exactly as before).
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to the input CSV file (required unless using the 'upload' subcommand)",
    )
    parser.add_argument(
        "--output-dir", default=str(ROOT / "reports"), help="Directory for exported artifacts"
    )
    parser.add_argument(
        "--dataset-name", default="quantlab_dataset", help="Base name used for exported files"
    )
    parser.add_argument(
        "--full-mode",
        action="store_true",
        help="Run the full research stack including signals, scoring, recommendations, anomaly detection, and time-series analysis",
    )

    # ``upload`` sub-command - the user-facing CSV upload workflow.
    # Uploaded files are validated in memory and run through the same pipeline.
    subparsers = parser.add_subparsers(dest="command")

    status_parser = subparsers.add_parser(
        "status",
        help="Show a quick local status overview for the QuantLab project",
        description="Print a concise status summary showing the project root, data folders, reports, and readiness.",
    )
    status_parser.set_defaults(command="status")

    quickstart_parser = subparsers.add_parser(
        "quickstart",
        help="Show the common commands for running QuantLab locally",
        description="Print the essential commands for setup, sample analysis, upload workflow, and status checks.",
    )
    quickstart_parser.set_defaults(command="quickstart")

    upload_parser = subparsers.add_parser(
        "upload",
        help="Upload a CSV file from disk and run the QuantLab analysis pipeline on it",
        description="Upload a CSV file and run the QuantLab analysis pipeline. "
        "The file is read into memory, validated, inspected, classified, "
        "planned, analyzed, and exported - reusing the same pipeline as the "
        "local-dataset workflow.",
        epilog="The dataset is inspected automatically; available analyses "
        "depend on the detected column structure, and unsupported analyses "
        "are skipped with an explanation rather than crashing.",
    )
    upload_parser.add_argument("file", help="Path to the CSV file to upload")
    upload_parser.add_argument(
        "--output-dir", default=str(ROOT / "reports"), help="Directory for exported artifacts"
    )
    upload_parser.add_argument(
        "--dataset-name", default="quantlab_dataset", help="Base name used for exported files"
    )
    upload_parser.add_argument(
        "--full-mode",
        action="store_true",
        help="Run the full research stack including signals, scoring, recommendations, anomaly detection, and time-series analysis",
    )

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if getattr(args, "command", None) == "status":
        print_project_status()
        return 0

    if getattr(args, "command", None) == "quickstart":
        print_quick_start()
        return 0

    # ``upload`` sub-command: user-facing CSV upload workflow.
    if getattr(args, "command", None) == "upload":
        return run_upload(args)

    # Default workflow: analyse a CSV specified via --csv.
    if not args.csv:
        print("Error: --csv <path> is required (or use the 'upload' or 'status' subcommand).")
        print("Run with --help for usage information.")
        return 1

    csv_path = Path(args.csv)
    output_dir = Path(args.output_dir)
    dataset_name = _sanitize_dataset_name(args.dataset_name)

    df = load_csv(csv_path)
    summary = build_analysis_summary(df, dataset_name=dataset_name)
    research = run_research_pipeline(df, dataset_name=dataset_name, full_mode=args.full_mode)

    # Enriched copy for the dashboard snapshot and metrics export; the
    # analysis engines above always see the original loaded columns.
    metrics_df = enrich_market_metrics(df)
    print_summary(df, summary, research, metrics_df=metrics_df)

    exported = export_outputs(metrics_df, research, output_dir, dataset_name)
    print("\nExported artifacts:")
    for path in exported:
        print(f"  - {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
