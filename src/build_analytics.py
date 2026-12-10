from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "portfolio.duckdb"
META_PATH = ROOT_DIR / "data" / "asset_metadata.csv"
SQL_PATH = ROOT_DIR / "sql" / "analytics.sql"


def compute_scope_kpis(daily_df: pd.DataFrame, currency: str = "THB", rf_rate: float = 0.025) -> dict:
    """Compute 3-year annualized risk & return KPIs for a single portfolio scope."""
    suffix = "usd" if currency == "USD" else "thb"
    val_col = f"portfolio_value_{suffix}"
    ret_col = f"daily_return_{suffix}"
    cum_col = f"cum_return_{suffix}"
    dd_col = f"drawdown_{suffix}"

    n_days = len(daily_df)
    total_return = float(daily_df[cum_col].iloc[-1])
    cagr = (1.0 + total_return) ** (252.0 / max(n_days - 1, 1)) - 1.0
    ann_vol = float(daily_df[ret_col].dropna().std(ddof=1) * np.sqrt(252))
    sharpe = (cagr - rf_rate) / ann_vol if ann_vol > 0 else np.nan
    max_dd = float(daily_df[dd_col].min())
    max_dd_date = str(pd.to_datetime(daily_df.loc[daily_df[dd_col].idxmin(), "trade_date"]).date())

    return {
        "latest_date": str(pd.to_datetime(daily_df["trade_date"].iloc[-1]).date()),
        "value": float(daily_df[val_col].iloc[-1]),
        "total_return_pct": round(total_return * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "max_dd_date": max_dd_date,
    }


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    # 1. Load asset dimension table (Sector & Asset Type)
    meta_df = pd.read_csv(META_PATH)
    con.execute("CREATE OR REPLACE TABLE dim_assets AS SELECT * FROM meta_df")

    # 2. Execute multi-scope analytical SQL views
    sql_script = SQL_PATH.read_text(encoding="utf-8")
    con.execute(sql_script)

    # 3. Compute multi-scope 3Y risk KPI comparison (ALL / TH / US)
    rf_rate = 0.025
    scoped_daily = con.execute("SELECT * FROM v_daily_portfolio_scoped ORDER BY scope, trade_date").df()

    kpi_rows = []
    for scope, default_ccy in [("ALL", "THB"), ("TH", "THB"), ("US", "THB"), ("US", "USD")]:
        sub = scoped_daily[scoped_daily["scope"] == scope].reset_index(drop=True)
        if sub.empty:
            continue
        k = compute_scope_kpis(sub, currency=default_ccy, rf_rate=rf_rate)
        kpi_rows.append(
            {
                "scope": scope,
                "currency": default_ccy,
                "latest_value": round(k["value"], 2),
                "total_ret_3y_pct": k["total_return_pct"],
                "cagr_pct": k["cagr_pct"],
                "ann_vol_pct": k["ann_vol_pct"],
                "sharpe": k["sharpe"],
                "max_dd_pct": k["max_dd_pct"],
                "max_dd_date": k["max_dd_date"],
            }
        )

    print("=== 1. Multi-Scope Risk KPIs (3Y Backtest, Rf = 2.5%) ===")
    print(pd.DataFrame(kpi_rows).to_string(index=False))

    print("\n=== 2. Sector Concentration (Combined ALL Scope) ===")
    sector_df = con.execute("""
        SELECT
            sector,
            COUNT(*) AS holdings,
            ROUND(SUM(value_thb), 2) AS value_thb,
            ROUND(SUM(weight_pct) * 100, 2) AS weight_pct
        FROM v_position_summary_scoped
        WHERE scope = 'ALL'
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

    print("\n=== 4. Seasonality-Aware Dividend Audit (H1/H2 Baseline) ===")
    audit_df = con.execute("SELECT * FROM v_dividend_audit").df()
    print(audit_df.to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()