import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
DB_PATH = ROOT_DIR / "data" / "portfolio.duckdb"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from portfolio_advisor import generate_portfolio_advice

st.set_page_config(
    page_title="Cross-Market Portfolio Risk & Quant Analytics",
    page_icon="📊",
    layout="wide",
)

SCOPE_OPTIONS = {
    "ALL": "ALL (Combined TH + US)",
    "TH": "TH (Thai Market Only)",
    "US": "US (US Market Only)",
}


def ensure_database() -> None:
    """Bootstrap DuckDB automatically on fresh clones or cloud deployments."""
    if DB_PATH.exists():
        return
    with st.spinner("Initializing market database (first-time setup)..."):
        subprocess.run([sys.executable, str(SRC_DIR / "ingest_prices.py")], check=True, cwd=str(ROOT_DIR))
        subprocess.run([sys.executable, str(SRC_DIR / "build_analytics.py")], check=True, cwd=str(ROOT_DIR))


@st.cache_data(ttl=300)
def load_scoped_views(db_path_str: str, scope: str) -> dict[str, pd.DataFrame]:
    """Load precomputed multi-scope analytical SQL views from DuckDB."""
    con = duckdb.connect(db_path_str, read_only=True)
    daily = con.execute(
        "SELECT * FROM v_daily_portfolio_scoped WHERE scope = ? ORDER BY trade_date",
        [scope],
    ).df()
    positions = con.execute(
        "SELECT * FROM v_position_summary_scoped WHERE scope = ? ORDER BY value_thb DESC",
        [scope],
    ).df()
    if scope == "ALL":
        fx = con.execute("SELECT * FROM v_fx_decomposition_1y").df()
        div_screen = con.execute("SELECT * FROM v_dividend_trap_screener").df()
        div_audit = con.execute("SELECT * FROM v_dividend_audit").df()
        aligned = con.execute(
            "SELECT trade_date, ticker, market, currency, adj_close, fx_rate_to_thb, usd_thb "
            "FROM v_aligned_prices ORDER BY trade_date, ticker"
        ).df()
    else:
        fx = con.execute("SELECT * FROM v_fx_decomposition_1y WHERE market = ?", [scope]).df()
        div_screen = con.execute("SELECT * FROM v_dividend_trap_screener WHERE market = ?", [scope]).df()
        div_audit = con.execute("SELECT * FROM v_dividend_audit WHERE market = ?", [scope]).df()
        aligned = con.execute(
            "SELECT trade_date, ticker, market, currency, adj_close, fx_rate_to_thb, usd_thb "
            "FROM v_aligned_prices WHERE market = ? ORDER BY trade_date, ticker",
            [scope],
        ).df()
    con.close()
    return {
        "daily": daily,
        "positions": positions,
        "fx": fx,
        "div_screen": div_screen,
        "div_audit": div_audit,
        "aligned": aligned,
    }


@st.cache_data(ttl=300)
def load_advisor(
    db_path_str: str,
    scope: str,
    currency: str,
    rf_rate: float,
    max_asset_cap: float,
    max_sector_cap: float,
    rebalance_band: float,
) -> tuple[pd.DataFrame, dict]:
    return generate_portfolio_advice(
        db_path=db_path_str,
        scope=scope,
        display_currency=currency,
        rf_rate=rf_rate,
        max_asset_weight=max_asset_cap,
        max_sector_weight=max_sector_cap,
        rebalance_band=rebalance_band,
    )


def fmt_money(val: float, currency: str, privacy: bool, decimals: int | None = None, signed: bool = False) -> str:
    if privacy:
        return f"•••••• {currency}"
    dec = (2 if currency == "USD" else 0) if decimals is None else decimals
    sign = "+" if signed else ""
    if currency == "USD":
        return f"${val:{sign},.{dec}f}"
    return f"{val:{sign},.{dec}f} THB"


def compute_kpis(daily: pd.DataFrame, currency: str, rf_rate: float) -> dict[str, float | str]:
    suffix = "usd" if currency == "USD" else "thb"
    val_col = f"portfolio_value_{suffix}"
    ret_col = f"daily_return_{suffix}"
    cum_col = f"cum_return_{suffix}"
    dd_col = f"drawdown_{suffix}"

    n_days = len(daily)
    total_return = float(daily[cum_col].iloc[-1])
    cagr = (1.0 + total_return) ** (252.0 / max(n_days - 1, 1)) - 1.0
    ann_vol = float(daily[ret_col].dropna().std(ddof=1) * np.sqrt(252))
    sharpe = (cagr - rf_rate) / ann_vol if ann_vol > 0 else np.nan
    max_dd = float(daily[dd_col].min())
    max_dd_date = str(pd.to_datetime(daily.loc[daily[dd_col].idxmin(), "trade_date"]).date())
    latest_date = str(pd.to_datetime(daily["trade_date"].iloc[-1]).date())
    total_val = float(daily[val_col].iloc[-1])
    latest_fx = (
        float(daily["usd_thb"].dropna().iloc[-1])
        if "usd_thb" in daily.columns and not daily["usd_thb"].dropna().empty
        else 1.0
    )
    return {
        "latest_date": latest_date,
        "total_val": total_val,
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_date": max_dd_date,
        "latest_fx": latest_fx,
    }


def main() -> None:
    ensure_database()

    # Sidebar: Scope & Display Controls
    st.sidebar.title("Portfolio Controls")
    scope = st.sidebar.selectbox(
        "Market Scope",
        options=["ALL", "TH", "US"],
        format_func=lambda k: SCOPE_OPTIONS[k],
        index=0,
    )
    default_ccy_idx = 1 if scope == "US" else 0
    currency = st.sidebar.radio(
        "Display Currency",
        options=["THB", "USD"],
        index=default_ccy_idx,
        horizontal=True,
        help="Switch all valuations, return curves, dividends, and rebalancing trades between THB and USD.",
    )
    privacy_mode = st.sidebar.toggle("Privacy Mode (Mask Monetary Values)", value=False)

    st.sidebar.divider()
    st.sidebar.subheader("Quant Advisor Parameters")
    default_rf = 4.0 if currency == "USD" else 2.5
    rf_rate = st.sidebar.slider("Risk-Free Rate (%)", min_value=0.0, max_value=6.0, value=default_rf, step=0.25) / 100.0
    max_asset_cap = st.sidebar.slider("Max Single-Asset Cap (%)", min_value=10, max_value=50, value=20, step=5) / 100.0
    max_sector_cap = st.sidebar.slider("Max Sector Cap (%)", min_value=15, max_value=65, value=25, step=5) / 100.0
    rebalance_band = st.sidebar.slider("Rebalance Tolerance Band (%)", min_value=1, max_value=5, value=2, step=1) / 100.0

    data = load_scoped_views(str(DB_PATH), scope)
    daily = data["daily"]
    positions = data["positions"]
    fx_df = data["fx"]
    div_screen = data["div_screen"]
    div_audit = data["div_audit"]
    aligned = data["aligned"]

    if daily.empty or positions.empty:
        st.warning(f"No holdings found for scope '{scope}'.")
        return

    suffix = "usd" if currency == "USD" else "thb"
    cum_col = f"cum_return_{suffix}"
    dd_col = f"drawdown_{suffix}"
    vol_col = f"rolling_vol_30d_{suffix}"

    kpis = compute_kpis(daily, currency=currency, rf_rate=rf_rate)

    # Header
    st.title("Cross-Market Portfolio Risk & Quant Analytics")
    st.caption(
        f"Scope: {SCOPE_OPTIONS[scope]} | Reporting Currency: {currency} | "
        f"Latest Close: {kpis['latest_date']} | USD/THB: {kpis['latest_fx']:.2f} | "
        f"Holdings: {len(positions)} Assets"
    )

    # Top KPI strip
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Portfolio Value", fmt_money(kpis["total_val"], currency, privacy_mode))
    c2.metric(f"3Y Total Return ({currency})", f"{kpis['total_return'] * 100:+.2f}%")
    c3.metric("Annualized CAGR", f"{kpis['cagr'] * 100:+.2f}%")
    c4.metric("Annualized Volatility", f"{kpis['ann_vol'] * 100:.2f}%")
    c5.metric(f"Sharpe ({rf_rate * 100:.2f}%)", f"{kpis['sharpe']:.2f}")
    c6.metric("Max Drawdown", f"{kpis['max_dd'] * 100:.2f}%", delta=kpis["max_dd_date"], delta_color="off")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Overview & Allocation",
            "2. Risk & Correlation",
            "3. FX Attribution (1Y)",
            "4. Dividend Quality & Audit",
            "5. Quant Advisor",
        ]
    )

    # =========================================================================
    # TAB 1: Overview & Allocation
    # =========================================================================
    with tab1:
        st.subheader(f"3-Year Cumulative Total Return & Drawdown ({currency})")
        fig_perf = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.68, 0.32],
            subplot_titles=(f"Cumulative Total Return ({currency} %)", "Drawdown from Peak (%)"),
        )
        fig_perf.add_trace(
            go.Scatter(
                x=daily["trade_date"],
                y=daily[cum_col] * 100.0,
                name="Cumulative Return (%)",
                line=dict(color="#1f77b4", width=2),
                fill="tozeroy",
                fillcolor="rgba(31, 119, 180, 0.12)",
            ),
            row=1,
            col=1,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=daily["trade_date"],
                y=daily[dd_col] * 100.0,
                name="Drawdown (%)",
                line=dict(color="#d62728", width=1.6),
                fill="tozeroy",
                fillcolor="rgba(214, 39, 40, 0.15)",
            ),
            row=2,
            col=1,
        )
        fig_perf.update_layout(height=480, margin=dict(l=20, r=20, t=40, b=20), showlegend=False)
        fig_perf.update_yaxes(ticksuffix="%", row=1, col=1)
        fig_perf.update_yaxes(ticksuffix="%", row=2, col=1)
        st.plotly_chart(fig_perf, width="stretch")

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Sector Concentration")
            sec_df = (
                positions.groupby("sector", as_index=False)["weight_pct"]
                .sum()
                .sort_values("weight_pct", ascending=True)
            )
            sec_df["weight_100"] = sec_df["weight_pct"] * 100.0
            fig_sec = px.bar(
                sec_df,
                x="weight_100",
                y="sector",
                orientation="h",
                text=sec_df["weight_100"].map(lambda v: f"{v:.1f}%"),
                labels={"weight_100": "Weight (%)", "sector": "Sector"},
                color="weight_100",
                color_continuous_scale="Blues",
            )
            fig_sec.update_layout(height=380, coloraxis_showscale=False, margin=dict(l=10, r=20, t=10, b=10))
            st.plotly_chart(fig_sec, width="stretch")

        with col_r:
            if scope == "ALL":
                st.subheader("Market Allocation (US vs. TH)")
                mkt_df = positions.groupby("market", as_index=False)["weight_pct"].sum()
                mkt_df["weight_100"] = mkt_df["weight_pct"] * 100.0
                fig_mkt = px.pie(
                    mkt_df,
                    names="market",
                    values="weight_100",
                    hole=0.55,
                    color="market",
                    color_discrete_map={"US": "#1f77b4", "TH": "#2ca02c"},
                )
            else:
                st.subheader(f"Position Weights ({scope})")
                pos_pie = positions[["ticker", "weight_pct"]].copy()
                pos_pie["weight_100"] = pos_pie["weight_pct"] * 100.0
                fig_mkt = px.pie(
                    pos_pie,
                    names="ticker",
                    values="weight_100",
                    hole=0.55,
                )
            fig_mkt.update_traces(textinfo="label+percent")
            fig_mkt.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_mkt, width="stretch")

    # =========================================================================
    # TAB 2: Risk & Correlation
    # =========================================================================
    with tab2:
        st.subheader(f"Rolling 30-Day Annualized Volatility ({currency})")
        vol_df = daily.dropna(subset=[vol_col])
        fig_vol = px.line(
            vol_df,
            x="trade_date",
            y=vol_df[vol_col] * 100.0,
            labels={"trade_date": "Date", "y": "Annualized Volatility (%)"},
        )
        fig_vol.add_hline(
            y=kpis["ann_vol"] * 100.0,
            line_dash="dash",
            line_color="#ff7f0e",
            annotation_text=f"3Y Full-Period Vol ({kpis['ann_vol'] * 100:.1f}%)",
        )
        fig_vol.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
        fig_vol.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_vol, width="stretch")

        st.subheader(f"Return Correlation Matrix (Daily {currency} Total Returns)")
        aligned_tr = aligned.copy()
        if currency == "USD":
            aligned_tr["tr_val"] = np.where(
                aligned_tr["currency"] == "USD",
                aligned_tr["adj_close"],
                aligned_tr["adj_close"] / aligned_tr["usd_thb"],
            )
        else:
            aligned_tr["tr_val"] = aligned_tr["adj_close"] * aligned_tr["fx_rate_to_thb"]

        piv = aligned_tr.pivot(index="trade_date", columns="ticker", values="tr_val").dropna()
        corr = piv.pct_change().dropna().corr()

        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            zmin=-1.0,
            zmax=1.0,
            color_continuous_scale="RdBu_r",
            aspect="auto",
        )
        fig_corr.update_layout(height=540, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_corr, width="stretch")

    # =========================================================================
    # TAB 3: FX Attribution (1Y)
    # =========================================================================
    with tab3:
        st.subheader("1-Year Return Attribution: Asset Performance vs. USD/THB FX Impact")
        us_fx = fx_df[fx_df["market"] == "US"].copy()

        if not us_fx.empty:
            fig_fx = go.Figure()
            fig_fx.add_trace(
                go.Bar(name="Asset Return (USD %)", x=us_fx["ticker"], y=us_fx["asset_return_1y_pct"], marker_color="#1f77b4")
            )
            fig_fx.add_trace(
                go.Bar(name="FX Impact (%)", x=us_fx["ticker"], y=us_fx["fx_impact_pct"], marker_color="#ff7f0e")
            )
            fig_fx.add_trace(
                go.Bar(name="Total THB Return (%)", x=us_fx["ticker"], y=us_fx["total_thb_return_1y_pct"], marker_color="#2ca02c")
            )
            fig_fx.update_layout(
                barmode="group",
                height=400,
                yaxis_ticksuffix="%",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_fx, width="stretch")
        else:
            st.info("Thai equities are denominated in THB and carry zero direct USD/THB translation impact.")

        st.subheader("USD/THB Exchange Rate History (3Y)")
        fig_rate = px.line(
            daily,
            x="trade_date",
            y="usd_thb",
            labels={"trade_date": "Date", "usd_thb": "USD/THB"},
        )
        fig_rate.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_rate, width="stretch")

        st.subheader("1-Year Return Attribution Table")
        fx_display = fx_df.copy()
        if privacy_mode:
            fx_display = fx_display.drop(columns=["current_value_thb"], errors="ignore")
        st.dataframe(fx_display, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 4: Dividend Quality & Audit
    # =========================================================================
    with tab4:
        st.subheader("Seasonality-Aware Dividend Audit (H1/H2 Baseline)")

        merged_div = div_audit.merge(
            positions[["ticker", "shares", "fx_rate_to_thb", "usd_thb"]],
            on="ticker",
            how="left",
        )
        merged_div["est_total_div_thb"] = merged_div["shares"] * merged_div["ttm_div_total"] * merged_div["fx_rate_to_thb"]
        merged_div["est_regular_div_thb"] = (
            merged_div["shares"] * merged_div["est_regular_div_ttm"] * merged_div["fx_rate_to_thb"]
        )

        div_divisor = kpis["latest_fx"] if currency == "USD" else 1.0
        tot_div_disp = float(merged_div["est_total_div_thb"].sum()) / div_divisor
        reg_div_disp = float(merged_div["est_regular_div_thb"].sum()) / div_divisor
        spec_div_disp = max(0.0, tot_div_disp - reg_div_disp)

        d1, d2, d3 = st.columns(3)
        d1.metric(f"Est. TTM Dividends ({currency})", fmt_money(tot_div_disp, currency, privacy_mode))
        d2.metric(f"Est. Sustainable Regular ({currency})", fmt_money(reg_div_disp, currency, privacy_mode))
        d3.metric(f"Special / Non-Recurring ({currency})", fmt_money(spec_div_disp, currency, privacy_mode))

        payers = div_audit[div_audit["ttm_yield_pct"] > 0].copy()
        if not payers.empty:
            fig_div = go.Figure()
            fig_div.add_trace(
                go.Bar(name="Regular Yield (%)", x=payers["ticker"], y=payers["regular_yield_pct"], marker_color="#2ca02c")
            )
            fig_div.add_trace(
                go.Bar(
                    name="Special / Excess Yield (%)",
                    x=payers["ticker"],
                    y=(payers["ttm_yield_pct"] - payers["regular_yield_pct"]).clip(lower=0.0),
                    marker_color="#ff7f0e",
                )
            )
            fig_div.update_layout(
                barmode="stack",
                height=380,
                yaxis_ticksuffix="%",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_div, width="stretch")

        st.subheader("Dividend Anomaly Audit Table")
        st.dataframe(div_audit, width="stretch", hide_index=True)

        st.subheader("Dividend Trap Screener")
        screen_display = div_screen.copy()
        if currency == "USD" and "est_annual_div_thb" in screen_display.columns:
            screen_display["est_annual_div_usd"] = (screen_display["est_annual_div_thb"] / div_divisor).round(2)
            screen_display = screen_display.drop(columns=["est_annual_div_thb"])
        if privacy_mode:
            screen_display = screen_display.drop(columns=["est_annual_div_thb", "est_annual_div_usd"], errors="ignore")
        st.dataframe(screen_display, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 5: Quant Advisor
    # =========================================================================
    with tab5:
        st.subheader(f"Constrained Max Sharpe + Risk Parity Plan ({scope} | {currency})")
        advice_df, meta = load_advisor(
            str(DB_PATH),
            scope=scope,
            currency=currency,
            rf_rate=rf_rate,
            max_asset_cap=max_asset_cap,
            max_sector_cap=max_sector_cap,
            rebalance_band=rebalance_band,
        )

        if meta["caps_relaxed"]:
            st.info(
                f"Dynamic Caps Applied for {scope} ({len(advice_df)} assets): "
                f"requested Asset {meta['req_asset_cap']*100:.0f}% / Sector {meta['req_sector_cap']*100:.0f}% "
                f"were automatically relaxed to Asset {meta['eff_asset_cap']*100:.1f}% / "
                f"Sector {meta['eff_sector_cap']*100:.1f}% for mathematical feasibility."
            )

        curr = meta["current_stats"]
        targ = meta["target_stats"]

        a1, a2, a3, a4 = st.columns(4)
        a1.metric(
            "Expected Return (Shrinkage)",
            f"{targ['exp_return'] * 100:+.2f}%",
            delta=f"{(targ['exp_return'] - curr['exp_return']) * 100:+.2f}% vs Current",
        )
        a2.metric(
            "Expected Volatility",
            f"{targ['ann_vol'] * 100:.2f}%",
            delta=f"{(targ['ann_vol'] - curr['ann_vol']) * 100:+.2f}% vs Current",
            delta_color="inverse",
        )
        a3.metric(
            "Expected Sharpe Ratio",
            f"{targ['sharpe']:.2f}",
            delta=f"{targ['sharpe'] - curr['sharpe']:+.2f} vs Current",
        )
        a4.metric(
            "Effective Caps (Asset / Sector)",
            f"{meta['eff_asset_cap'] * 100:.1f}% / {meta['eff_sector_cap'] * 100:.1f}%",
            delta="SLSQP Converged" if meta["optimizer_success"] else "Risk-Parity Fallback",
            delta_color="off",
        )

        col_w, col_s = st.columns([1.4, 1.0])
        with col_w:
            st.markdown("**Current vs. Target Asset Weights (%)**")
            w_chart = advice_df.sort_values("weight_pct", ascending=False)
            fig_w = go.Figure()
            fig_w.add_trace(
                go.Bar(name="Current (%)", x=w_chart["ticker"], y=w_chart["weight_pct"] * 100.0, marker_color="#94a3b8")
            )
            fig_w.add_trace(
                go.Bar(name="Target (%)", x=w_chart["ticker"], y=w_chart["target_weight"] * 100.0, marker_color="#1f77b4")
            )
            fig_w.add_hline(y=meta["eff_asset_cap"] * 100.0, line_dash="dash", line_color="#d62728")
            fig_w.update_layout(barmode="group", height=380, yaxis_ticksuffix="%", margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_w, width="stretch")

        with col_s:
            st.markdown("**Post-Blend Sector Cap Check (%)**")
            sec_chk = (
                advice_df.groupby("sector", as_index=False)[["weight_pct", "target_weight"]]
                .sum()
                .sort_values("target_weight", ascending=False)
            )
            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Bar(name="Current (%)", x=sec_chk["sector"], y=sec_chk["weight_pct"] * 100.0, marker_color="#94a3b8")
            )
            fig_sc.add_trace(
                go.Bar(name="Target (%)", x=sec_chk["sector"], y=sec_chk["target_weight"] * 100.0, marker_color="#2ca02c")
            )
            fig_sc.add_hline(y=meta["eff_sector_cap"] * 100.0, line_dash="dash", line_color="#d62728")
            fig_sc.update_layout(barmode="group", height=380, yaxis_ticksuffix="%", margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_sc, width="stretch")

        st.markdown(f"**Actionable Rebalancing Plan (Quant Weights + RSI-14 Timing, {currency})**")
        trade_col_label = f"trade_value_{currency.lower()}"
        disp = advice_df[
            [
                "ticker",
                "sector",
                "weight_pct",
                "target_weight",
                "weight_diff",
                "trade_value_display",
                "rsi_14",
                "trend_regime",
                "action",
                "rationale",
            ]
        ].copy()
        disp["weight_pct"] = (disp["weight_pct"] * 100.0).round(2)
        disp["target_weight"] = (disp["target_weight"] * 100.0).round(2)
        disp["weight_diff"] = (disp["weight_diff"] * 100.0).round(2)
        if privacy_mode:
            disp = disp.drop(columns=["trade_value_display"])
        else:
            disp["trade_value_display"] = disp["trade_value_display"].round(2 if currency == "USD" else 0)
            disp = disp.rename(columns={"trade_value_display": trade_col_label})

        st.dataframe(disp, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()