# Implementation Plan (Locked)

## Step 0 — Data download
- Download and place:
  - `data/raw/fear_greed.csv`
  - `data/raw/hyperliquid_trades.csv`
- Expected line counts (incl. header):
  - `fear_greed.csv`: 2645
  - `hyperliquid_trades.csv`: 211225

## Step 1 — Project setup
- Keep helper functions in a single `utils.py` at project root.
- Keep notebook-first flow for evaluator readability.

## Step 2 — Validation
- In notebooks, top guard cell checks raw file existence.
- In alignment notebook, add validation cell to assert:
  - date range overlap,
  - merge produces zero null sentiment rows,
  - row counts before/after merge are consistent.

## Step 3 — Analysis decisions
- Sentiment granularity: Option A (binary Fear/Greed).
- Segmentation:
  - Primary: leverage bands.
  - Secondary: frequent vs infrequent traders.

## Step 4 — Part C actionable output
- Add `Strategy Rules` section in Part C notebook.
- Print exactly two rules with computed values.

## Step 5 — Reporting
- Include minimum required figures in final report:
  - Figure 1: Avg daily PnL Fear vs Greed.
  - Figure 2: Trade count + avg leverage by regime.
  - Figure 3: High/Low leverage segment comparison by sentiment.

## Step 6 — Bonus
- Only after Steps 0–5 complete.
- Time-box bonus notebook to 20 minutes maximum.
