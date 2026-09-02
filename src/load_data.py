"""Load and inspect trading data from a CSV file.

This script loads a raw ``{ASSET}_{TIMEFRAME}.csv`` file via
:class:`DatasetManager` and prints a summary of the dataset: the first
five rows, column names, data types, shape, and missing-value counts.
The asset and timeframe labels are parameters so the script works with
*any* dataset in the repository, not just BTC.
"""

import pandas as pd

from core.dataset_manager import DatasetManager


def load_data(asset: str = "BTC", timeframe: str = "1min") -> pd.DataFrame:
    """Load a raw trading CSV into a pandas DataFrame.

    Uses :class:`DatasetManager` to discover, validate, and cache the
    dataset.  The file is expected to follow the
    ``{ASSET}_{TIMEFRAME}.csv`` naming convention in ``data/raw/``.

    Parameters
    ----------
    asset : str, optional
        The asset label (first part of the filename), by default
        ``"BTC"``.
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


def print_summary(df: pd.DataFrame, dataset_name: str = "dataset") -> None:
    """Print a summary of the DataFrame to stdout."""
    print("=" * 60)
    print(f"{dataset_name} - Summary")
    print("=" * 60)

    # First five rows
    print("\n--- First Five Rows ---")
    print(df.head())

    # Column names
    print("\n--- Column Names ---")
    print(df.columns.tolist())

    # Data types
    print("\n--- Data Types ---")
    print(df.dtypes)

    # Shape of the dataframe
    print("\n--- Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    # Missing value counts
    print("\n--- Missing Value Counts ---")
    print(df.isnull().sum())

    print("\n" + "=" * 60)
    print("Summary complete.")
    print("=" * 60)


def main(asset: str = "BTC", timeframe: str = "1min") -> None:
    """Entry point: load the data and print its summary."""
    try:
        df = load_data(asset, timeframe)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    print_summary(df, dataset_name=f"{asset} {timeframe}")


if __name__ == "__main__":
    main()
