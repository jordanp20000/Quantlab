"""Clean a raw trading-data CSV.

This script loads a raw CSV file via :class:`DatasetManager`, performs basic
cleaning operations (removing unused columns, parsing datetime columns,
sorting, resetting the index), and saves the result to the
``data/processed/`` directory.

The dataset is identified by its *asset* and *timeframe* labels, which
correspond to the ``{ASSET}_{TIMEFRAME}.csv`` convention in ``data/raw/``.
Any asset/timeframe pair is accepted, making the pipeline fully
dataset-agnostic.

Cleaning steps:
    1. Load ``{ASSET}_{TIMEFRAME}.csv`` from ``data/raw/``
    2. Remove the ``"Unnamed: 0"`` column if it exists
    3. Convert any recognized datetime column (e.g. ``system_time``,
       ``timestamp``, ``datetime``, …) to pandas datetime
    4. Sort the dataframe by the detected datetime column
    5. Reset the index
    6. Save the cleaned dataframe as ``{ASSET}_{TIMEFRAME}_clean.csv``
       in ``data/processed/``
    7. Print the number of rows and columns after cleaning
"""

import os

import pandas as pd

from core.data_inspector import to_datetime_lenient
from core.dataset_manager import DatasetManager, _DATETIME_COLUMN_NAMES
from pandas_utils import as_series


def load_raw_data(asset: str = "BTC", timeframe: str = "1min") -> pd.DataFrame:
    """Load a raw trading CSV into a pandas DataFrame.

    Uses :class:`DatasetManager` to discover, validate, and cache the
    dataset.  The file is expected to follow the
    ``{ASSET}_{TIMEFRAME}.csv`` naming convention in ``data/raw/``.

    Parameters
    ----------
    asset : str, optional
        The asset label (first part of the filename), by default ``"BTC"``.
    timeframe : str, optional
        The timeframe label (second part of the filename), by default
        ``"1min"``.

    Returns
    -------
    pandas.DataFrame
        The loaded trading data.

    Raises
    ------
    FileNotFoundError
        If the data file does not exist.
    ValueError
        If the dataset is missing required columns.
    """
    dm = DatasetManager()
    return dm.load(asset, timeframe)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a trading DataFrame.

    Removes the ``"Unnamed: 0"`` column if present, parses any
    recognized datetime column, sorts by that column, and resets the
    index.

    Parameters
    ----------
    df : pandas.DataFrame
        The raw DataFrame loaded from CSV.

    Returns
    -------
    pandas.DataFrame
        The cleaned DataFrame.
    """
    # 2. Remove the "Unnamed: 0" column if it exists
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # 3. Convert any recognized datetime column to pandas datetime
    for col in df.columns:
        if str(col).lower() in _DATETIME_COLUMN_NAMES:
            df[col] = to_datetime_lenient(as_series(df[col]))

    # 4. Sort the dataframe by the detected datetime column
    datetime_cols = [c for c in df.columns if str(c).lower() in _DATETIME_COLUMN_NAMES]
    if datetime_cols:
        df = df.sort_values(by=datetime_cols[0])

    # 5. Reset the index
    df = df.reset_index(drop=True)

    return df


def main(
    asset: str = "BTC",
    timeframe: str = "1min",
) -> None:
    """Entry point: load, clean, save, and report on the data."""
    # Resolve paths relative to this script so it works from any
    # working directory.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(script_dir, "..", "data", "processed")
    output_filename = f"{asset}_{timeframe}_clean.csv"
    output_path = os.path.join(processed_dir, output_filename)

    # Load the raw data
    try:
        df = load_raw_data(asset, timeframe)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    print(f"Loaded raw data: {df.shape[0]} rows x {df.shape[1]} columns")

    # Clean the data
    df_clean = clean_data(df)

    # 6. Save the cleaned dataframe
    os.makedirs(processed_dir, exist_ok=True)
    df_clean.to_csv(output_path, index=False)
    print(f"Saved cleaned data to: {output_path}")

    # 7. Print the number of rows and columns after cleaning
    print("\n--- Cleaned Data Summary ---")
    print(f"Rows: {df_clean.shape[0]}, Columns: {df_clean.shape[1]}")


if __name__ == "__main__":
    main()
