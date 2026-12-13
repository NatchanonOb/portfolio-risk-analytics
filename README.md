# Cross-Market Portfolio Risk & Quant Analytics

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20Analytics-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Visualizations-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

An end-to-end **multi-currency (THB/USD) portfolio risk, dividend quality, and quantitative rebalancing platform** built with **Python, DuckDB, SciPy, Plotly, and Streamlit**. Designed for investors managing cross-market equities across the **Stock Exchange of Thailand (SET)** and **US markets (NYSE/NASDAQ)**.

> **Live Demo:** [Open Interactive Dashboard on Streamlit Cloud](https://portfolio-risk-analytics-xrev9gcd5sz23bpypcskq7.streamlit.app/)
> *Note: The hosted demo runs on the public sample ledger (`data/transactions.csv`) with automatic cloud bootstrapping. Personal portfolio files remain strictly local via `.gitignore`.*

---

## Key Features

- **Automated Multi-Currency ETL Pipeline:** Ingests 3 years of daily OHLCV prices, cash dividends, and `USD/THB` (`THB=X`) exchange rates via Yahoo Finance v8 REST API into an embedded **DuckDB** analytical database.
- **Baseline + Delta Transaction Ledger:** Computes open positions using **Weighted Average Cost (WAC)**, validates against oversells, and tracks **Realized P&L** across incremental `BUY`/`SELL` events.
- **Multi-Scope Analytics (`ALL` / `TH` / `US`) & Dual Currency (`THB` / `USD`):** Dynamically switches all return curves, risk KPIs, holdings tables, dividend estimates, and rebalancing trade amounts between combined and single-market scopes.
- **1-Year FX Return Attribution:** Decomposes US equity total returns into pure **Asset Return (USD)** versus **USD/THB FX Impact**.
- **Seasonality-Aware Dividend Audit (H1/H2):** Separates sustainable recurring yields from one-off special dividend spikes by comparing payouts against half-year (`H1` final vs. `H2` interim) historical medians—eliminating false positives on Thai semi-annual dividend stocks.
- **Constrained Quant Portfolio Advisor:** Blends shrinkage-adjusted **Constrained Max Sharpe (SLSQP)** with **Inverse-Volatility Risk Parity**, applying iterative simplex projection (`enforce_weight_caps`) to strictly guarantee post-blend single-asset and sector caps, paired with **Wilder RSI-14** and **MA50/MA200** trend timing signals.
- **Broker-Style Holdings & Privacy Mode:** Displays cost basis, unrealized/realized P&L with green/red formatting, ledger history, one-click live data refresh, and a Privacy Mode toggle to mask monetary values for screen sharing or demos.

---

## Architecture & Data Flow

```text
Yahoo Finance v8 REST API (3Y OHLCV, Dividends, THB=X)
                       │
                       ▼
          src/ingest_prices.py  ◄──  src/build_portfolio.py
          (src/yahoo_client.py)      (Baseline + Delta WAC Ledger)
                       │
                       ▼
           data/portfolio.duckdb
           ├── portfolio_holdings / transactions / realized_pnl
           ├── raw_prices / dim_assets
           └── 8 Analytical SQL Views (sql/analytics.sql)
                 ├── v_aligned_prices          (Date spine + forward-fill)
                 ├── v_daily_portfolio_scoped  (ALL/TH/US daily THB & USD)
                 ├── v_position_summary_scoped (Weights & unrealized P&L)
                 ├── v_fx_decomposition_1y     (Asset vs. FX attribution)
                 ├── v_dividend_trap_screener  (Yield sustainability)
                 └── v_dividend_audit          (H1/H2 seasonality audit)
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
 src/portfolio_advisor.py     app/dashboard.py
 (SLSQP + Risk Parity +       (5-Tab Streamlit UI,
  Simplex Cap Projection)      Privacy Mode & Live Refresh)
```

---

## Engineering Highlights

1. **Cross-Market Holiday Calendar Alignment:** SET and US exchanges observe different market holidays. `v_aligned_prices` constructs a unified trading date spine and forward-fills prices and FX rates using DuckDB window functions (`LAST_VALUE(... IGNORE NULLS)`), while `v_daily_portfolio_scoped` enforces full-coverage dates per scope to prevent artificial jumps in return and drawdown series.
2. **Eliminating False Positives in Dividend Anomaly Detection:** Comparing semi-annual Thai dividend stocks against a single overall median falsely flags larger H1 final payouts as anomalies. Partitioning the 3-year baseline by payout half (`H1` vs. `H2`) isolates genuine special dividend spikes while keeping consistent payers clean.
3. **Strict Post-Blend Sector Caps & Dynamic Feasibility:** Blending a constrained Max Sharpe vector with an unconstrained Risk Parity vector can push low-volatility sectors (e.g., Banking) above the target sector cap. Iterative simplex projection enforces caps both pre- and post-blend, with automatic cap relaxation when scoping down to small single-market universes.

---

## Dashboard Overview (5 Tabs)

| Tab | Analytical Focus |
| :--- | :--- |
| **1. Overview & Holdings** | 3Y cumulative total return & drawdown, sector/market allocation, broker-style current holdings table (`Unrealized` & `Realized P&L`), and transaction ledger viewer |
| **2. Risk & Correlation** | Rolling 30-day annualized volatility and cross-market daily total return correlation heatmap |
| **3. FX Attribution (1Y)** | Grouped 1Y Asset Return vs. USD/THB FX Impact breakdown and 3-year `USD/THB` history |
| **4. Dividend Quality & Audit** | Estimated TTM vs. sustainable regular dividends, stacked yield breakdown, anomaly audit table, and dividend trap screener |
| **5. Quant Advisor** | Constrained Max Sharpe + Risk Parity target weights, post-blend sector cap verification, and actionable rebalancing plan with RSI-14 timing |

---

## Screenshots

### 1. Portfolio Overview & Drawdown
![Portfolio Overview](assets/overview.png)

### 2. Seasonality-Aware Dividend Audit (H1/H2)
![Dividend Audit](assets/dividend_audit.png)

### 3. Constrained Quant Advisor & Sector Cap Verification
![Quant Advisor](assets/quant_advisor.png)

---

## Repository Structure

```text
portfolio-risk-analytics/
├── app/
│   └── dashboard.py            # 5-tab Streamlit + Plotly dashboard with auto-bootstrap
├── assets/
│   ├── dividend_audit.png      # Seasonality-aware H1/H2 dividend audit screenshot
│   ├── overview.png            # Portfolio overview & drawdown screenshot
│   └── quant_advisor.png       # Constrained quant advisor & sector cap screenshot
├── data/
│   ├── asset_metadata.csv      # Sector & asset-type dimension table
│   ├── portfolio.csv           # Public sample holdings fallback
│   └── transactions.csv        # Public sample BUY/SELL ledger (used on Cloud)
├── sql/
│   └── analytics.sql           # 8 DuckDB analytical SQL views (540+ lines)
├── src/
│   ├── build_analytics.py      # Materializes views & prints multi-scope risk KPIs
│   ├── build_portfolio.py      # Baseline + Delta WAC ledger & realized P&L engine
│   ├── estimate_us_shares.py   # Utility for estimating fractional US shares
│   ├── ingest_prices.py        # DuckDB ETL runner
│   ├── portfolio_advisor.py    # Constrained optimizer, simplex cap projection & RSI signals
│   └── yahoo_client.py         # Lightweight Yahoo Finance v8 chart API client
├── requirements.txt
└── README.md
```

---

## Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/NatchanonOb/portfolio-risk-analytics.git
cd portfolio-risk-analytics

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the ETL pipeline and build analytical SQL views
python src/ingest_prices.py
python src/build_analytics.py

# 4. Launch the interactive dashboard
streamlit run app/dashboard.py
```

### Using Your Own Private Portfolio Locally

Private files are excluded via `.gitignore` so personal financial data is never pushed to GitHub:
1. Create `data/my_portfolio.csv` using the same columns as `data/portfolio.csv` (`ticker,market,currency,shares,avg_cost`).
2. Initialize an incremental trade ledger with `python src/build_portfolio.py --init-empty` (creates `data/my_transactions.csv`).
3. Log future `BUY`/`SELL` trades in `data/my_transactions.csv` and click **Refresh Market Data** inside the dashboard sidebar.

---

## Roadmap (Phase 2)

- **New Cash Deployment Planner:** Buy-only allocation engine for deploying fresh capital (`X THB`) respecting Thai 100-share board lots, US fractional shares, and `USD/THB` FX timing percentiles.
- **Benchmark & CAPM Attribution:** Alpha, Beta, and relative drawdown against S&P 500 (`^GSPC`) and SET Index (`^SET.BK`).
- **BI Export Layer:** Export DuckDB marts for self-service dashboards in Tableau Public / Power BI / Looker Studio.

---

## Disclaimer

This project is built for personal analytics, software engineering, and educational purposes only. It does not constitute financial or investment advice.