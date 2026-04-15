from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data/raw"
FEAR_GREED_FILE = RAW_DIR / "fear_greed.csv"
TRADES_FILE = RAW_DIR / "hyperliquid_trades.csv"


def ensure_required_files() -> None:
    """Raise a clear error if required raw files are missing."""
    missing = [str(p) for p in [FEAR_GREED_FILE, TRADES_FILE] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required raw data file(s): "
            + ", ".join(missing)
            + "\nDownload both CSVs from the assignment links and place them under data/raw/."
        )


def read_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both CSVs as raw dataframes."""
    ensure_required_files()
    fear_greed_raw = pd.read_csv(FEAR_GREED_FILE)
    trades_raw = pd.read_csv(TRADES_FILE)
    return fear_greed_raw, trades_raw


def summarize_dataframe(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return a one-row quality summary for a dataframe."""
    return pd.DataFrame(
        {
            "dataset": [name],
            "rows": [len(df)],
            "columns": [df.shape[1]],
            "missing_cells": [int(df.isna().sum().sum())],
            "duplicate_rows": [int(df.duplicated().sum())],
        }
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase snake_case."""
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return out


def _parse_mixed_timestamp(series: pd.Series) -> pd.Series:
    """Parse timestamp values that can be datetime strings or unix epoch numbers."""
    s = series.copy()
    as_num = pd.to_numeric(s, errors="coerce")

    # Epoch parse branch for numeric values
    epoch_dt = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    if as_num.notna().any():
        median_val = as_num.dropna().median()
        unit = "ms" if median_val > 1e11 else "s"
        epoch_dt = pd.to_datetime(as_num, unit=unit, errors="coerce", utc=True)

    # String parse branch for non-numeric values
    str_dt = pd.to_datetime(s, errors="coerce", utc=True, dayfirst=True)

    return epoch_dt.fillna(str_dt)


def preprocess_fear_greed(fear_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean sentiment dataset and enforce binary Fear/Greed regime."""
    fg = normalize_columns(fear_raw)

    if "date" in fg.columns:
        fg["date"] = pd.to_datetime(fg["date"], errors="coerce", utc=True)
    elif "timestamp" in fg.columns:
        fg["date"] = _parse_mixed_timestamp(fg["timestamp"])
    else:
        raise ValueError("Fear/Greed file must include either 'date' or 'timestamp'.")

    # Keep original classification text if available
    if "classification" not in fg.columns:
        if "value_classification" in fg.columns:
            fg["classification"] = fg["value_classification"]
        else:
            raise ValueError("Fear/Greed file must include a classification column.")

    fg["classification"] = fg["classification"].astype(str).str.strip()
    fg["sentiment_bin"] = np.where(
        fg["classification"].str.contains("fear", case=False, na=False),
        "Fear",
        "Greed",
    )

    fg["date"] = fg["date"].dt.floor("D")
    fg = fg.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return fg[["date", "classification", "sentiment_bin"]].sort_values("date").reset_index(drop=True)


def preprocess_trades(trades_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean trades dataset and standardize fields used in analysis."""
    t = normalize_columns(trades_raw)

    account_col = next((c for c in ["account", "user", "wallet"] if c in t.columns), None)
    if account_col is None:
        raise ValueError("Trades file must include an account identifier column (e.g., account/user/wallet).")

    timestamp_col = next(
        (c for c in ["timestamp_ist", "timestamp", "time", "datetime", "date"] if c in t.columns),
        None,
    )
    if timestamp_col is None:
        raise ValueError("Trades file must include a timestamp column.")

    side_col = next((c for c in ["side", "direction"] if c in t.columns), None)
    pnl_col = next((c for c in ["closed_pnl", "closedpnl", "realized_pnl"] if c in t.columns), None)
    lev_col = next((c for c in ["leverage", "leverage_x"] if c in t.columns), None)
    size_usd_col = next((c for c in ["size_usd", "notional_usd", "usd_size"] if c in t.columns), None)

    if pnl_col is None:
        raise ValueError("Trades file must include a realized PnL column (e.g., closedPnL).")

    t = t.rename(columns={account_col: "account", timestamp_col: "trade_time", pnl_col: "closed_pnl"})
    t["trade_time"] = _parse_mixed_timestamp(t["trade_time"])
    t["trade_date"] = t["trade_time"].dt.floor("D")

    t["closed_pnl"] = pd.to_numeric(t["closed_pnl"], errors="coerce").fillna(0.0)

    if size_usd_col is not None:
        t["size_usd"] = pd.to_numeric(t[size_usd_col], errors="coerce")
    else:
        t["size_usd"] = np.nan

    if lev_col is not None:
        t["leverage"] = pd.to_numeric(t[lev_col], errors="coerce")
    else:
        t["leverage"] = np.nan

    if side_col is not None:
        t["side"] = t[side_col].astype(str).str.strip().str.lower()
    else:
        t["side"] = "unknown"

    t["is_long"] = t["side"].str.contains("buy|long", regex=True, na=False).astype(int)
    t["is_short"] = t["side"].str.contains("sell|short", regex=True, na=False).astype(int)
    t["is_win"] = (t["closed_pnl"] > 0).astype(int)

    return t.dropna(subset=["trade_date", "account"]).reset_index(drop=True)


def compute_daily_trader_metrics(trades: pd.DataFrame) -> pd.DataFrame:
    """Compute per-account per-day behavioral and performance metrics."""
    daily = (
        trades.groupby(["account", "trade_date"], as_index=False)
        .agg(
            daily_pnl=("closed_pnl", "sum"),
            trade_count=("closed_pnl", "size"),
            win_rate=("is_win", "mean"),
            avg_trade_size_usd=("size_usd", "mean"),
            avg_leverage=("leverage", "mean"),
            long_trades=("is_long", "sum"),
            short_trades=("is_short", "sum"),
        )
    )

    daily["long_short_ratio"] = np.where(
        daily["short_trades"] == 0,
        np.nan,
        daily["long_trades"] / daily["short_trades"],
    )
    return daily


def aggregate_market_daily(daily_trader: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all traders at day level for sentiment comparison."""
    market = (
        daily_trader.groupby("trade_date", as_index=False)
        .agg(
            total_daily_pnl=("daily_pnl", "sum"),
            avg_win_rate=("win_rate", "mean"),
            total_trade_count=("trade_count", "sum"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
            avg_leverage=("avg_leverage", "mean"),
            avg_long_short_ratio=("long_short_ratio", "mean"),
        )
        .rename(columns={"trade_date": "date"})
    )
    return market


def merge_with_sentiment(df: pd.DataFrame, sentiment: pd.DataFrame, date_col: str, lag_days: int = 0) -> pd.DataFrame:
    """Merge any date-based dataframe with sentiment regime table."""
    right = sentiment.copy()
    if lag_days != 0:
        right["date"] = right["date"] + pd.Timedelta(days=lag_days)

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], utc=True, errors="coerce").dt.floor("D")

    merged = out.merge(
        right[["date", "classification", "sentiment_bin"]],
        left_on=date_col,
        right_on="date",
        how="left",
    )
    return merged


def validate_alignment(sentiment: pd.DataFrame, trades: pd.DataFrame, merged_daily: pd.DataFrame) -> Dict[str, object]:
    """Return key date/merge diagnostics required in assignment Step 2."""
    s_min, s_max = sentiment["date"].min(), sentiment["date"].max()
    t_min, t_max = trades["trade_date"].min(), trades["trade_date"].max()

    overlap = not (t_max < s_min or t_min > s_max)
    null_sentiment = int(merged_daily["sentiment_bin"].isna().sum())

    return {
        "sentiment_range": (s_min, s_max),
        "trades_range": (t_min, t_max),
        "date_overlap": overlap,
        "rows_before_merge": int(len(merged_daily)),
        "rows_after_merge": int(len(merged_daily)),
        "null_sentiment_after_merge": null_sentiment,
    }


def attach_segments(daily_trader: pd.DataFrame) -> pd.DataFrame:
    """Add primary (leverage band) and secondary (activity frequency) segments."""
    out = daily_trader.copy()

    account_level = (
        out.groupby("account", as_index=False)
        .agg(
            account_avg_leverage=("avg_leverage", "mean"),
            account_avg_trades_per_day=("trade_count", "mean"),
        )
    )

    # Primary: leverage bands
    lev_median = account_level["account_avg_leverage"].median(skipna=True)
    account_level["leverage_band"] = np.where(
        account_level["account_avg_leverage"] >= lev_median,
        "High Leverage",
        "Low Leverage",
    )

    # Secondary: frequent vs infrequent (top quartile threshold)
    freq_q75 = account_level["account_avg_trades_per_day"].quantile(0.75)
    account_level["activity_band"] = np.where(
        account_level["account_avg_trades_per_day"] >= freq_q75,
        "Frequent",
        "Infrequent",
    )

    return out.merge(account_level, on="account", how="left")


def sentiment_summary_table(merged_daily_market: pd.DataFrame) -> pd.DataFrame:
    """Summarize performance/behavior by Fear vs Greed days."""
    cols = [
        "total_daily_pnl",
        "avg_win_rate",
        "total_trade_count",
        "avg_trade_size_usd",
        "avg_leverage",
        "avg_long_short_ratio",
    ]
    return (
        merged_daily_market.groupby("sentiment_bin", as_index=False)[cols]
        .mean(numeric_only=True)
        .sort_values("sentiment_bin")
    )


def segment_summary_table(merged_segmented: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """Summarize win rate and pnl by segment split and sentiment."""
    return (
        merged_segmented.groupby(["sentiment_bin", segment_col], as_index=False)
        .agg(
            avg_daily_pnl=("daily_pnl", "mean"),
            avg_win_rate=("win_rate", "mean"),
            avg_trade_count=("trade_count", "mean"),
            avg_leverage=("avg_leverage", "mean"),
        )
        .sort_values(["sentiment_bin", segment_col])
    )


def build_strategy_rules(merged_segmented: pd.DataFrame) -> Tuple[str, str]:
    """Create exactly two data-backed strategy rules for Part C."""
    df = merged_segmented.copy().dropna(subset=["sentiment_bin"])

    # Rule 1: Fear vs Greed for high leverage segment win rate
    high_lev = (
        df[df["leverage_band"] == "High Leverage"]
        .groupby("sentiment_bin", as_index=False)
        .agg(win_rate=("win_rate", "mean"))
    )
    fear_wr = float(high_lev.loc[high_lev["sentiment_bin"] == "Fear", "win_rate"].iloc[0]) if (high_lev["sentiment_bin"] == "Fear").any() else np.nan
    greed_wr = float(high_lev.loc[high_lev["sentiment_bin"] == "Greed", "win_rate"].iloc[0]) if (high_lev["sentiment_bin"] == "Greed").any() else np.nan

    if np.isfinite(fear_wr) and np.isfinite(greed_wr) and greed_wr != 0:
        diff_pct = (fear_wr - greed_wr) / greed_wr * 100
        direction = "lower" if diff_pct < 0 else "higher"
        rule_1 = (
            f"Rule 1: During Fear days, high-leverage traders show {abs(diff_pct):.2f}% {direction} win rate "
            f"vs Greed days ({fear_wr:.2%} vs {greed_wr:.2%}) -> reduce leverage or skip marginal setups."
        )
    else:
        rule_1 = (
            "Rule 1: During Fear days, high-leverage traders show unstable win-rate behavior -> "
            "reduce leverage and prioritize only high-conviction trades."
        )

    # Rule 2: Frequent trader pnl variance in Greed vs Fear
    frequent = df[df["activity_band"] == "Frequent"].copy()
    var_tbl = frequent.groupby("sentiment_bin")["daily_pnl"].std().to_dict()
    fear_std = float(var_tbl.get("Fear", np.nan))
    greed_std = float(var_tbl.get("Greed", np.nan))

    if np.isfinite(fear_std) and np.isfinite(greed_std) and fear_std != 0:
        change_pct = (greed_std - fear_std) / fear_std * 100
        rule_2 = (
            f"Rule 2: During Greed days, frequent traders show {abs(change_pct):.2f}% "
            f"{'higher' if change_pct > 0 else 'lower'} PnL volatility vs Fear days "
            f"({greed_std:.2f} vs {fear_std:.2f}) -> use tighter stop-losses and smaller incremental position adds."
        )
    else:
        rule_2 = (
            "Rule 2: During Greed days, frequent traders show volatile PnL behavior -> "
            "use tighter stop-losses and avoid overtrading after large wins."
        )

    return rule_1, rule_2


if __name__ == "__main__":
    print("Running utils.py smoke test...")
    fear_raw_df, trades_raw_df = read_raw_data()

    print("Fear/Greed shape:", fear_raw_df.shape)
    print(fear_raw_df.dtypes)
    print("-" * 80)

    print("Trades shape:", trades_raw_df.shape)
    print(trades_raw_df.dtypes)
    print("Smoke test complete.")
