"""End-to-end validation of the dataset-agnostic pipeline.

Runs the real pipeline (DatasetManager -> Inspector -> Classifier ->
Capability Detection -> Planner) over the BTC sample dataset and two
non-BTC datasets, then demonstrates filename invariance and dataset
independence. Run from the repository root with the project venv.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import pandas as pd

from core.dataset_manager import DatasetManager
from core.pipeline import build_analysis_bundle

dm = DatasetManager()
print("Discovered assets:", dm.list_assets())
print("Discovered datasets:", dm.list_datasets())

plans = {}
for asset, tf in [("BTC", "1min"), ("ADA", "1min"), ("ETH", "5min")]:
    df = dm.load(asset, tf)
    bundle = build_analysis_bundle(df.head(500), dataset_name=f"{asset}_{tf}")
    plan = bundle["plan"]
    insp = plan.inspection
    plans[f"{asset}_{tf}"] = plan
    print(f"\n=== {asset}_{tf} ({len(df)} rows x {len(df.columns)} cols) ===")
    print("  dataset type :", plan.dataset_type, f"({plan.confidence:.0%} confidence)")
    print("  engines      :", plan.engines)
    print("  datetime cols:", insp.datetime_columns)
    print("  asset ident. :", insp.possible_asset_identifier)
    print("  timeframe    :", insp.possible_timeframe)
    print("  pre-process  :", plan.pre_processing)
    print("  capabilities :", plan.capabilities.explanation[:120], "...")

# --- Requirement 14: filename invariance ------------------------------------
btc_path = os.path.join("data", "raw", "BTC_1min.csv")
renamed_path = os.path.join("data", "raw", "ZZZ_completely_different_name.csv")
shutil_ok = False
try:
    df_direct = pd.read_csv(btc_path, nrows=500)
    plan_direct = build_analysis_bundle(df_direct, dataset_name="whatever")["plan"]

    import shutil

    shutil.copyfile(btc_path, renamed_path)
    shutil_ok = True
    df_renamed = pd.read_csv(renamed_path, nrows=500)
    plan_renamed = build_analysis_bundle(df_renamed, dataset_name="zzz")["plan"]

    same = (
        plan_direct.dataset_type == plan_renamed.dataset_type
        and plan_direct.engines == plan_renamed.engines
        and plan_direct.pre_processing == plan_renamed.pre_processing
    )
    print("\nFilename invariance (BTC_1min.csv -> ZZZ_completely_different_name.csv):")
    print("  identical analysis:", same)
finally:
    if shutil_ok and os.path.exists(renamed_path):
        os.remove(renamed_path)

# --- Requirement 15: independence --------------------------------------------
btc = plans["BTC_1min"]
ada = plans["ADA_1min"]
print("\nIndependence BTC vs ADA:")
print("  separate plan objects :", btc is not ada)
print("  separate inspections  :", btc.inspection is not ada.inspection)
print("  separate capabilities :", btc.capabilities is not ada.capabilities)
print("  ADA type:", ada.dataset_type, "| BTC type:", btc.dataset_type)
