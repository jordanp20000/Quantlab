from pathlib import Path

import pandas as pd

from app import ensure_time_ordered, export_outputs, resolve_project_root, run_research_pipeline


def test_resolve_project_root_finds_repository_root(tmp_path: Path) -> None:
    repo_root = tmp_path / "quantlab-repo"
    (repo_root / "src").mkdir(parents=True)
    (repo_root / "config.json").write_text("{}", encoding="utf-8")

    resolved = resolve_project_root(repo_root / "src" / "app.py")

    assert resolved == repo_root


def test_ensure_time_ordered_sorts_shuffled_rows() -> None:
    df = pd.DataFrame({
        "timestamp": ["2024-01-03", "2024-01-01", "2024-01-02"],
        "value": [3.0, 1.0, 2.0],
    })

    out = ensure_time_ordered(df)

    assert out["value"].tolist() == [1.0, 2.0, 3.0]
    assert out.index.tolist() == [0, 1, 2]


def test_ensure_time_ordered_leaves_ordered_data_untouched() -> None:
    df = pd.DataFrame({
        "timestamp": ["2024-01-01", "2024-01-02"],
        "value": [1.0, 2.0],
    })

    assert ensure_time_ordered(df) is df


def test_ensure_time_ordered_ignores_frames_without_datetime() -> None:
    df = pd.DataFrame({"a": [3, 1, 2]})

    assert ensure_time_ordered(df) is df


def test_run_research_pipeline_omits_deep_research_sections_by_default() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=200, freq="min"),
            "open": 100 + pd.Series(range(200), dtype=float),
            "high": 101 + pd.Series(range(200), dtype=float),
            "low": 99 + pd.Series(range(200), dtype=float),
            "close": 100.5 + pd.Series(range(200), dtype=float),
            "volume": [100 + i for i in range(200)],
        }
    )

    research = run_research_pipeline(df, dataset_name="default_report_test")

    assert research["score"] is None
    assert research["signals"] == []
    assert research["recommendations"] == []
    assert research["ts_result"] is None
    assert "Research Signals" not in research["report_html"]
    assert "Recommendations" not in research["report_html"]
    assert "Time-Series Analysis" not in research["report_html"]


def test_run_research_pipeline_populates_deep_research_sections_in_full_mode() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=200, freq="min"),
            "open": 100 + pd.Series(range(200), dtype=float),
            "high": 101 + pd.Series(range(200), dtype=float),
            "low": 99 + pd.Series(range(200), dtype=float),
            "close": 100.5 + pd.Series(range(200), dtype=float),
            "volume": [100 + i for i in range(200)],
        }
    )

    research = run_research_pipeline(df, dataset_name="deep_report_test", full_mode=True)

    assert research["score"] is not None
    assert research["signals"]
    assert research["recommendations"]
    assert research["ts_result"] is not None
    assert research["backtest_result"] is not None
    assert "Time-Series Analysis" in research["report_html"]
    assert "QuantLab Score" in research["report_html"]
    assert "Research Signals" in research["report_html"]
    assert "Recommendations" in research["report_html"]
    assert "Backtest" in research["report_html"]
    assert "Market Microstructure Analysis" in research["report_html"]


def test_export_outputs_creates_report_css(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=50, freq="min"),
            "open": 100 + pd.Series(range(50), dtype=float),
            "high": 101 + pd.Series(range(50), dtype=float),
            "low": 99 + pd.Series(range(50), dtype=float),
            "close": 100.5 + pd.Series(range(50), dtype=float),
            "volume": [100 + i for i in range(50)],
        }
    )
    research = run_research_pipeline(df, dataset_name="css_export_test", full_mode=False)

    output_dir = tmp_path / "report_output"
    export_outputs(df, research, output_dir, "css_export_test")

    report_html = output_dir / "css_export_test_report.html"
    report_css = output_dir / "report.css"
    assert report_html.exists()
    assert report_css.exists()
    assert ".container" in report_css.read_text(encoding="utf-8")
    assert 'rel="stylesheet" href="report.css"' in report_html.read_text(encoding="utf-8")


def test_status_command_reports_project_overview(capsys: object) -> None:
    from app import main

    exit_code = main(["status"])
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "QuantLab project status" in captured
    assert "Project root" in captured
    assert "Reports" in captured


def test_quickstart_command_lists_common_commands(capsys: object) -> None:
    from app import main

    exit_code = main(["quickstart"])
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "QuantLab quick start" in captured
    assert "python run_quantlab.py --csv data/raw/sample_ohlcv.csv --dataset-name sample" in captured
    assert "python run_quantlab.py upload data/raw/sample_ohlcv.csv --dataset-name sample" in captured
    assert "python run_quantlab.py status" in captured

