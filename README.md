# QuantLab

A Python tool for inspecting CSV market data, figuring out what kind of dataset you have, running the right analysis, and exporting a clean report.

QuantLab is intentionally lightweight and offline. It works from your machine, uses your own CSV files, and skips unsupported analyses instead of crashing.

## What it does

- Loads a CSV from disk and validates it
- Checks columns, missing values, duplicates, and datetime fields
- Identifies whether the dataset looks like OHLCV, order book, or generic time-series data
- Runs only the analyses the dataset can actually support
- Exports metrics, plots, and a research-style HTML report

This project is useful for local analysis, demos, internal research, and quick data exploration without needing a web app or cloud service.

## Quick start

Requirements: Python 3.10+

```bash
git clone <your-repo-url> QuantLab
cd QuantLab
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

Run the included sample dataset:

```bash
python run_quantlab.py --csv data/raw/sample_ohlcv.csv --dataset-name sample
```

You can also use the upload-style command:

```bash
python run_quantlab.py upload data/raw/sample_ohlcv.csv --dataset-name sample
```

## Using your own CSV

```bash
python run_quantlab.py upload path/to/your_data.csv --dataset-name mydata
```

The workflow will:

1. load and validate the file
2. inspect the table structure
3. classify the dataset
4. choose the supported analysis pipeline
5. export the results into the reports folder

If the data supports it, you can add `--full-mode` for the deeper research stack.

## Supported dataset patterns

QuantLab is built to be flexible, not locked to one schema. It handles cases like:

- regular numeric CSVs with a few columns
- OHLCV-style data using `open`, `high`, `low`, `close`, and `volume`
- time-based datasets with fields like `timestamp`, `system_time`, or `date`
- order-book or microstructure-style data

If a check is not relevant, it is skipped cleanly rather than breaking the run.

## Output files

The app writes results into the reports directory by default:

- `<name>_metrics.csv` — calculated metrics and derived values
- `<name>_report.html` — summary report in HTML
- `plots/` — charts generated during the run

## Project structure

```text
QuantLab/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── app.py
│   ├── upload.py
│   ├── metrics.py
│   ├── core/
│   ├── math_engine/
│   ├── time_series/
│   ├── research/
│   └── visualizations.py
├── tests/
├── reports/
├── README.md
├── requirements.txt
├── pyproject.toml
├── config.json
├── run_quantlab.py
├── LICENSE
└── .gitignore
```

## Running tests

```bash
.venv\Scripts\python -m pytest tests/ -q     # Windows
python -m pytest tests/ -q                   # macOS / Linux
```

## Keep or remove

For a local research project, the code and tests are the important parts.

- Keep the license if you plan to share or publish the project
- Keep the security file only if you expect public GitHub use or external reporting
- The contributor guide is optional unless you want a public contribution workflow

For a private or local-only project, it is perfectly reasonable to keep the repo lean and skip the extra policy files.

## Notes

QuantLab is meant for personal research and offline workflows. If you are working with large CSV files, it is usually better to keep them outside the repository or in a local data folder that fits your storage setup.
