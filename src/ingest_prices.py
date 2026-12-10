from pathlib import Path
import duckdb
import pandas as pd
from build_portfolio import sync_portfolio_from_ledger
from yahoo_client import fetch_history

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "portfolio.duckdb"

# Resolve holdings from Baseline + Transaction Ledger before fetching market history
portfolio, ledger_df, realized_df, source = sync_portfolio_from_ledger()
print(f"Loaded portfolio from: {source}")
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

# Persist holdings, ledger history, realized P&L, and raw market prices into DuckDB
con = duckdb.connect(str(DB_PATH))
con.execute("CREATE OR REPLACE TABLE portfolio_holdings AS SELECT * FROM portfolio")

con.execute("""
    CREATE OR REPLACE TABLE transactions (
        trade_date DATE,
        ticker VARCHAR,
        market VARCHAR,
        currency VARCHAR,
        action VARCHAR,
        shares DOUBLE,
        price DOUBLE,
        fee DOUBLE
    )
""")
if not ledger_df.empty:
    con.execute("""
        INSERT INTO transactions
        SELECT
            CAST(trade_date AS DATE), ticker, market, currency, action,
            CAST(shares AS DOUBLE), CAST(price AS DOUBLE), CAST(fee AS DOUBLE)
        FROM ledger_df
    """)

con.execute("""
    CREATE OR REPLACE TABLE realized_pnl (
        trade_date DATE,
        ticker VARCHAR,
        market VARCHAR,
        currency VARCHAR,
        shares_sold DOUBLE,
        sell_price DOUBLE,
        cost_basis DOUBLE,
        realized_pnl DOUBLE
    )
""")
if not realized_df.empty:
    con.execute("""
        INSERT INTO realized_pnl
        SELECT
            CAST(trade_date AS DATE), ticker, market, currency,
            CAST(shares_sold AS DOUBLE), CAST(sell_price AS DOUBLE),
            CAST(cost_basis AS DOUBLE), CAST(realized_pnl AS DOUBLE)
        FROM realized_df
    """)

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