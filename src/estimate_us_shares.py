from pathlib import Path
import pandas as pd
from yahoo_client import fetch_history

# Market close date corresponding to the brokerage snapshot (set to None for latest available close)
US_SNAPSHOT_DATE = None

INPUT_PATH = Path("data/my_portfolio.csv")
BACKUP_PATH = Path("data/my_portfolio_raw_backup.csv")

# Read from backup if the primary CSV has already been normalized to 5 columns
source_path = BACKUP_PATH if BACKUP_PATH.exists() else INPUT_PATH
df = pd.read_csv(source_path)

required_cols = {"ticker", "market", "currency", "shares", "avg_cost", "total_cost", "snapshot_value"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing required columns {missing_cols} in {source_path}")

# Back up the original 8-column snapshot file before overwriting
if not BACKUP_PATH.exists():
    df.to_csv(BACKUP_PATH, index=False)
    print(f"Backed up raw file to: {BACKUP_PATH}")

target_date = pd.to_datetime(US_SNAPSHOT_DATE).date() if US_SNAPSHOT_DATE else None
missing_mask = df["shares"].isna()

print(f"\nBack-calculating shares using Close on or before {US_SNAPSHOT_DATE or 'latest available'}:")
for idx, row in df[missing_mask].iterrows():
    ticker = row["ticker"]
    hist = fetch_history(ticker, period="1mo")
    if hist.empty:
        raise RuntimeError(f"Failed to fetch price history for {ticker}")

    if target_date is not None:
        hist = hist[hist["trade_date"] <= target_date]
        if hist.empty:
            raise RuntimeError(f"No closing price found for {ticker} on or before {target_date}")

    latest_row = hist.iloc[-1]
    used_date = latest_row["trade_date"]
    close_price = float(latest_row["close_price"])

    est_shares = float(row["snapshot_value"]) / close_price
    est_avg_cost = float(row["total_cost"]) / est_shares

    df.loc[idx, "shares"] = round(est_shares, 6)
    df.loc[idx, "avg_cost"] = round(est_avg_cost, 4)

    print(
        f"  {ticker:<5} | date={used_date} | close=${close_price:>7.2f} "
        f"| est_shares={est_shares:>9.6f} | est_avg_cost=${est_avg_cost:>7.2f}"
    )

# Export normalized 5-column schema to data/my_portfolio.csv
clean_df = df[["ticker", "market", "currency", "shares", "avg_cost"]].copy()
clean_df.to_csv(INPUT_PATH, index=False)

print(f"\nSaved clean 5-column portfolio to: {INPUT_PATH}")
print(clean_df.to_string(index=False))