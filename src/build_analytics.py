from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "portfolio.duckdb"
META_PATH = ROOT_DIR / "data" / "asset_metadata.csv"
SQL_PATH = ROOT_DIR / "sql" / "analytics.sql"

con = duckdb.connect(str(DB_PATH))

# 1. Load asset dimension table (Sector & Asset Type)
meta_df = pd.read_csv(META_PATH)
con.execute("CREATE OR REPLACE TABLE dim_assets AS SELECT * FROM meta_df")

# 2. Execute analytical SQL views
sql_script = SQL_PATH.read_text(encoding="utf-8")
con.execute(sql_script)

# 3. Compute portfolio-level 3Y risk KPIs (THB total return basis)
daily = con.execute("SELECT * FROM v_daily_portfolio").df()
rf_rate = 0.025  # Assumed 2.5% annual THB risk-free rate

n_days = len(daily)
total_return = daily["cum_return"].iloc[-1]
cagr = (1.0 + total_return) ** (252.0 / max(n_days - 1, 1)) - 1.0
ann_vol = daily["daily_return"].dropna().std(ddof=1) * np.sqrt(252)
sharpe = (cagr - rf_rate) / ann_vol if ann_vol > 0 else np.nan
max_dd = daily["drawdown"].min()
max_dd_date = daily.loc[daily["drawdown"].idxmin(), "trade_date"]

print("=== 1. Portfolio Risk KPIs (3Y Backtest, THB Total Return) ===")
print(f"Latest Date         : {daily['trade_date'].iloc[-1]}")
print(f"Total Value (THB)   : {daily['portfolio_value_thb'].iloc[-1]:,.2f} THB")
print(f"3Y Total Return     : {total_return * 100:+.2f}%")
print(f"Annualized (CAGR)   : {cagr * 100:+.2f}%")
print(f"Annualized Vol      : {ann_vol * 100:.2f}%")
print(f"Sharpe Ratio (2.5%) : {sharpe:.2f}")
print(f"Max Drawdown        : {max_dd * 100:.2f}% (on {max_dd_date})")

print("\n=== 2. Sector Concentration ===")
sector_df = con.execute("""
    SELECT
        sector,
        COUNT(*) AS holdings,
        ROUND(SUM(value_thb), 2) AS value_thb,
        ROUND(SUM(weight_pct) * 100, 2) AS weight_pct
    FROM v_position_summary
    GROUP BY sector
    ORDER BY weight_pct DESC
""").df()
print(sector_df.to_string(index=False))

print("\n=== 3. 1Y Return Decomposition (Asset vs FX Impact - US Stocks) ===")
fx_df = con.execute("""
    SELECT ticker, asset_return_1y_pct, fx_return_1y_pct, total_thb_return_1y_pct, fx_impact_pct
    FROM v_fx_decomposition_1y
    WHERE market = 'US'
""").df()
print(fx_df.to_string(index=False))

print("\n=== 4. Dividend Trap Screener & Est. Passive Income ===")
div_df = con.execute("SELECT * FROM v_dividend_trap_screener").df()
print(div_df.to_string(index=False))
print(f"\nTotal Est. Annual Dividends: {div_df['est_annual_div_thb'].sum():,.2f} THB/year")

con.close()