# Finance Dashboard

A local Streamlit app for exploring your own bank transaction history — income vs. expenses, 50/30/20 budget benchmarking, category and merchant breakdowns, and ARIMA-based spending forecasts.

Runs entirely on your machine. Nothing is uploaded anywhere — the CSV you load only lives in the browser session's memory for that run.

## Features

- **CSV ingestion** — understands Navy Federal's export format natively, and falls back to a generic `Date / Description / Amount[/ Category]` layout for most other banks
- **Auto-categorization** — maps common transaction categories, with keyword-based inference when no category column is present
- **50/30/20 analysis** — benchmarks Needs / Wants / Savings against budget targets
- **6 chart types** — income vs. expenses, category donut, trend lines, spending heatmap, savings rate, top merchants
- **Budget insights** — rules-based coaching: overspending alerts, savings rate warnings, dining flags
- **Forecasting** — ARIMA(1,1,0) per-bucket projections (needs ≥4 months of data)
- **Raw data explorer** — filter, search, and export your transactions

## Setup

```bash
bash setup_and_run.sh
```

This creates a virtual environment, installs dependencies, and launches the app at **http://localhost:8501**.

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run finance_dashboard.py
```

## Try it with sample data

`sample_transactions.csv` contains synthetic (fake) transactions matching the expected format — upload it via the sidebar to see the dashboard in action without using real financial data.

## How to export from your bank

1. Log into your bank's online portal
2. Go to **Accounts → [Your Account] → Transaction History**
3. Click **Export** → choose **CSV** → select your date range
4. Upload the file via the sidebar

## Project structure

```
finance_dashboard.py   # Streamlit app: ingestion, categorization, analytics, UI
setup_and_run.sh       # One-time setup + launcher
requirements.txt
sample_transactions.csv  # Synthetic demo data
```

## Adding months

Upload CSVs one at a time — the app deduplicates on `(date, amount, description)` so overlapping exports won't double-count. Data persists within a session; re-upload each time you start the app.

## Customizing categories

Edit `CATEGORY_MAP` and `_KEYWORD_RULES` in `finance_dashboard.py` to adjust how merchants are classified.
