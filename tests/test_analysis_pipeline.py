import pandas as pd

from core.config_loader import load_config
from core.pipeline import build_analysis_bundle


def test_build_analysis_bundle_returns_inspection_classification_and_plan():
    df = pd.DataFrame(
        {
            "system_time": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "midpoint": [100.0, 101.0, 102.0],
            "spread": [0.5, 0.4, 0.6],
            "buys": [100, 120, 130],
            "sells": [90, 100, 110],
        }
    )

    bundle = build_analysis_bundle(df, dataset_name="demo")

    assert bundle["inspection"].dataset_size == (3, 5)
    assert bundle["classification"].dataset_type == "Order Book Data"
    assert bundle["plan"].engines
    assert bundle["summary"]["dataset_name"] == "demo"


def test_load_config_returns_expected_defaults():
    config = load_config()

    assert config["dashboard"]["title"] == "QuantLab Research Platform"
    assert config["logging"]["level"] == "INFO"
    assert config["paths"]["reports_dir"] == "reports"
