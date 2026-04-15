# Final Report — Trader Performance vs Market Sentiment

## Methodology

1. Load and audit both datasets (shape, missing values, duplicates).
2. Standardize timestamps to UTC and aggregate trader records to daily level.
3. Merge daily trader metrics with daily binary sentiment (`Fear` vs `Greed`).
4. Compare performance and behavior metrics by sentiment regime.
5. Segment traders by:
   - Primary: leverage bands (`High Leverage` vs `Low Leverage`)
   - Secondary: activity (`Frequent` vs `Infrequent`)
6. Generate exactly two strategy rules based on computed outputs.

## Insights (fill from notebook outputs)

- Insight 1:
- Insight 2:
- Insight 3:

## Strategy Recommendations

- Rule 1:
- Rule 2:

## Figures checklist (minimum required)

- [ ] **Figure 1**: Box plot or bar chart — average daily PnL on Fear days vs Greed days.
- [ ] **Figure 2**: Grouped bar — trade count and average leverage by sentiment regime.
- [ ] **Figure 3**: Segment comparison table — win rate and PnL for high vs low leverage traders split by Fear/Greed.

## Reproducibility notes

- Raw files must exist at:
  - [data/raw/fear_greed.csv](data/raw/fear_greed.csv)
  - [data/raw/hyperliquid_trades.csv](data/raw/hyperliquid_trades.csv)
- Run notebooks in numeric order.

## Extension note

- Optional future extension: use numeric sentiment score (instead of binary regime) for richer sensitivity analysis.
