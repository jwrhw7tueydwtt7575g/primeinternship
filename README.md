# Trader Performance vs Market Sentiment (Round-0 Assignment)

This repository contains a complete, reproducible workflow for analyzing how Bitcoin Fear/Greed sentiment relates to Hyperliquid trader behavior and performance.

## Step 0 — Download data (mandatory)

Download both files manually from the provided Google Drive links and place them under [data/raw](data/raw):

- Fear/Greed dataset link: `https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view?usp=sharing`
- Hyperliquid trades dataset link: `https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view?usp=sharing`

Required filenames (exact):

1. [data/raw/fear_greed.csv](data/raw/fear_greed.csv)
2. [data/raw/hyperliquid_trades.csv](data/raw/hyperliquid_trades.csv)

Expected counts after download:

- `fear_greed.csv`: **2645 lines** including header (**2644 data rows**)
- `hyperliquid_trades.csv`: **211225 lines** including header (**211224 data rows**)

> All notebooks include a top guard cell that raises a clear error if these files are missing.

## Project layout

- [utils.py](utils.py): all helper functions (loading, cleaning, feature engineering, segmentation, summaries, rule generation).
- [notebooks/01_data_audit.ipynb](notebooks/01_data_audit.ipynb): schema checks, missing values, duplicates.
- [notebooks/02_eda_alignment.ipynb](notebooks/02_eda_alignment.ipynb): timestamp normalization and date-alignment validation.
- [notebooks/03_analysis_partA_B_C.ipynb](notebooks/03_analysis_partA_B_C.ipynb): Part A/B/C analysis and strategy rules.
- [notebooks/04_bonus_model.ipynb](notebooks/04_bonus_model.ipynb): optional bonus model (time-box: 20 minutes max).
- [reports/final_report.md](reports/final_report.md): final write-up and figure checklist.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

1. Complete **Step 0** data download.
2. Run notebooks in order:
   - 01_data_audit
   - 02_eda_alignment
   - 03_analysis_partA_B_C
   - 04_bonus_model (optional, only after first 3 are complete)

## Locked analysis decisions

- Sentiment granularity: **Option A** (binary Fear/Greed).
- Segmentation: **Option A** (leverage bands) as primary, **Option B** (frequent vs infrequent traders) as secondary.
- Note in report: numeric sentiment scoring is a possible extension.

## Figures and alignment note

- Figures are produced in [notebooks/03_analysis_partA_B_C.ipynb](notebooks/03_analysis_partA_B_C.ipynb) and summarized in [reports/final_report.md](reports/final_report.md).
- Sentiment at day $t-1$ is joined to trades at day $t$ to avoid lookahead leakage.
