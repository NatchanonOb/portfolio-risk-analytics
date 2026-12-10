from pathlib import Path
import duckdb
import pandas as pd
from yahoo_client import fetch_history

# Prefer local personal portfolio if present; otherwise fall back to anonymized sample data
csv_path = "data/my_portfolio.csv" if Path("data/my_portfolio.csv").exists() else "data/portfolio.csv"
print(f"Loaded portfolio from: {csv_path}")
portfolio = pd.read_csv(csv_path)
tickers = portfolio["ticker"].dropna().unique().tolist()

# Include USD/THB exchange rate for cross-market currency conversion
all_symbols = tickers + ["THB=X"]

records = []
for symbol in all_symbols:
    print(f"Downloading {symbol}...")
    df = fetch_history(symbol, period="3y")
    if df.empty:
        print(f"  [!] No data found for {symbol}")
        continue
    records.append(df)

prices_df = pd.concat(records, ignore_index=True)

# Persist holdings and raw market history into DuckDB
con = duckdb.connect("data/portfolio.duckdb")
con.execute("CREATE OR REPLACE TABLE portfolio_holdings AS SELECT * FROM portfolio")
con.execute("CREATE OR REPLACE TABLE raw_prices AS SELECT * FROM prices_df")

summary = con.execute("""
    SELECT
        ticker,
        COUNT(*) AS trading_days,
        MIN(trade_date) AS first_date,
        MAX(trade_date) AS last_date,
        ROUND(SUM(dividends), 2) AS total_div_3y
    FROM raw_prices
    GROUP BY ticker
    ORDER BY ticker
""").df()

print("\n--- Ingestion Summary ---")
print(summary.to_string(index=False))
con.close()