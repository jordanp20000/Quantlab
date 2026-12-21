# QuantLab

### Local, evidence-first market data analysis

**Not investment advice.** See [DISCLAIMER.md](DISCLAIMER.md).

QuantLab reads a local CSV file, checks which analyses the data supports, and
writes a report, charts, metrics, and evidence findings. It runs on your
machine and does not need a server or database.

**Repository:** https://github.com/jordanp20000/quantlab-engine

> **Status:** This repository holds an earlier release. The current version,
> with predictive validation, expanded risk analytics, and research
> interpretation, lives at https://github.com/jordanp20000/quantlab-engine.

| Capability | What you get |
|------------|----------------|
| **Evidence findings** | Estimates, 95% bootstrap intervals, p-values, Benjamini-Hochberg q-values, and test-specific verdicts |
| **Statistical analysis** | Summary stats, rolling z-scores, EWMA, volatility, correlation, skewness, kurtosis, entropy |
| **Predictive validation** | Walk-forward out-of-sample forecast errors, benchmarks, rolling accuracy, signal stability |
| **Risk and probability** | Drawdown, recovery time, rolling drawdown, expected shortfall, downside deviation, Sharpe/Sortino/Calmar, VaR/CVaR, stress scenarios, Monte Carlo simulation, correlation and covariance |
| **Research interpretation** | Financial meaning, strength, persistence, out-of-sample survival, and evidence still needed for each finding |
| **Overfitting checks** | Probabilistic and deflated Sharpe ratios, PBO, White Reality Check, Hansen SPA |
| **Research tools** | Portfolio optimization, Monte Carlo/bootstrap simulations, stress scenarios |
| **Reports** | Offline HTML report, charts, metrics CSV, and JSON artifacts |

---

## Quick start

Requirements: Python 3.10+.

```bash
git clone https://github.com/jordanp20000/quantlab-engine.git
cd quantlab-engine
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Check the installation:

```bash
quantlab-app status
```

Analyze a CSV file:

```bash
quantlab-app --csv path/to/data.csv --dataset-name mydata
```

Or use the upload workflow, which prints an inspection report first:

```bash
quantlab-app upload path/to/data.csv --dataset-name mydata
```

Open the HTML report in your browser when a run finishes:

```bash
quantlab-app --csv path/to/data.csv --dataset-name mydata --open
```

Run the repeatable demo on synthetic sample data:

```bash
quantlab-app demo
```

You can also run it from a source checkout:

```bash
python examples/run_demo.py
```

Without installing the package, use `PYTHONPATH=src python -m app` in place of
`quantlab-app`.

---

## What a run checks

The statistical engine tests each numeric column with three finding families:

- **Mean return** — is the average return different from zero?
- **Serial correlation** — do returns depend on the previous return?
- **Normality (Jarque-Bera)** — do returns look normally distributed?

Each finding gets an estimate, a 95% bootstrap interval where it applies, a raw
p-value, a Benjamini-Hochberg q-value, and one verdict. The verdict rule
depends on the test:

| Rule | Tests | Supported when |
|------|-------|----------------|
| `two_condition` | Mean, serial correlation | q < 0.05 **and** the 95% interval excludes zero |
| `q_only` | Jarque-Bera | q < 0.05 (no interval exists for this test) |

A finding is **Weak** when only one condition of `two_condition` holds, and
**Not supported** otherwise. Findings that are weak or not supported say so in
the report.

---

## Outputs

A CSV run writes to `quantlab_output/` by default:

- `<dataset>_metrics.csv`
- `<dataset>_report.html`
- `report.css`
- `plots/`
- `<dataset>_findings.json` — evidence findings with intervals, rules, and verdicts
- `<dataset>_predictive.json` — walk-forward predictive validation results

The console prints an evidence summary with verdict counts. The HTML report is
a single offline page that links to the shared `report.css` file.

---

## CLI surface

| Command | Role |
|---------|------|
| `status` | Check package, dependencies, and output directory |
| `quickstart` | Show common commands |
| `demo` | Run the repeatable demo on synthetic sample data |
| `--csv <file>` | Main analysis workflow |
| `upload <file>` | Validate and inspect a CSV, then run the main workflow |
| `evidence <file>` | Print evidence findings and write `<dataset>_evidence.json` |
| `overfit <file>` | Overfitting and data-snooping checks |
| `optimize <file>` | Mean-variance, minimum-variance, or Sharpe optimization |
| `simulate <file>` | Monte Carlo, bootstrap, or historical simulation |
| `stress <file>` | Named additive stress scenarios |

Use `--full-mode` with `--csv` or `upload` to add signals, scoring,
recommendations, anomaly detection, time-series analysis, and a backtest.

See [USER_GUIDE.md](USER_GUIDE.md) for all options and examples.

---

## Project layout

```
src/
  app.py                 # CLI entry point
  core/                  # Inspection, classification, planning, pipeline
  math_engine/           # Statistical engine, evidence findings, risk, overfitting
  research/              # Signals, scoring, recommendations, predictive validation, risk analytics, HTML report
  quantlab/              # SDK, simulation, product modules
  metrics.py             # Derived market metrics
  upload.py              # CSV upload validation
tests/                   # Unit and integration tests
examples/                # Repeatable demo script and samples
docs/                    # Design specs, plans, and reference docs
```

---

## Tests

```bash
python -m pytest -q
```

---

## Docs

- [USER_GUIDE.md](USER_GUIDE.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [DISCLAIMER.md](DISCLAIMER.md)
- [docs/superpowers/specs/2026-12-20-statistical-evidence-engine-design.md](docs/superpowers/specs/2026-12-20-statistical-evidence-engine-design.md)

## Author

**Jordan Powell** — Economics + Data Science, Morehouse College.

## License

MIT — see [LICENSE](LICENSE).
