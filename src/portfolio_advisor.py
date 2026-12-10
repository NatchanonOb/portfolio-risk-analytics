import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "portfolio.duckdb"


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style 14-day Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_technical_signals(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute RSI-14, MA50, MA200, and trend regime per ticker."""
    rows = []
    for ticker, grp in prices_df.sort_values("trade_date").groupby("ticker"):
        close = grp["close_price"].astype(float)
        rsi_14 = float(compute_rsi(close, window=14).iloc[-1])
        latest = float(close.iloc[-1])
        ma50 = float(close.rolling(50, min_periods=20).mean().iloc[-1])
        ma200 = float(close.rolling(200, min_periods=60).mean().iloc[-1])

        dist_ma200_pct = ((latest / ma200) - 1.0) * 100.0 if ma200 > 0 else 0.0

        if latest >= ma50 and ma50 >= ma200:
            trend = "Strong Uptrend"
        elif latest < ma50 and latest >= ma200:
            trend = "Pullback in Uptrend"
        elif latest >= ma50 and latest < ma200:
            trend = "Early Recovery"
        else:
            trend = "Downtrend"

        if rsi_14 <= 35.0:
            rsi_zone = "Oversold"
        elif rsi_14 >= 70.0:
            rsi_zone = "Overbought"
        else:
            rsi_zone = "Neutral"

        rows.append(
            {
                "ticker": ticker,
                "rsi_14": round(rsi_14, 1),
                "ma50": round(ma50, 2),
                "ma200": round(ma200, 2),
                "dist_ma200_pct": round(dist_ma200_pct, 2),
                "trend_regime": trend,
                "rsi_zone": rsi_zone,
            }
        )
    return pd.DataFrame(rows)


def compute_feasible_caps(
    tickers: list[str],
    sectors: dict[str, str],
    req_asset_cap: float,
    req_sector_cap: float,
) -> tuple[float, float, bool]:
    """Compute mathematically feasible asset and sector caps for any portfolio universe."""
    n = len(tickers)
    if n <= 1:
        return 1.0, 1.0, (req_asset_cap < 1.0 or req_sector_cap < 1.0)

    unique_sectors = sorted(set(sectors.get(t, "Other") for t in tickers))
    sector_counts = {
        sec: sum(1 for t in tickers if sectors.get(t, "Other") == sec)
        for sec in unique_sectors
    }

    eff_asset_cap = max(req_asset_cap, 1.0 / n + 1e-4)
    eff_sector_cap = max(req_sector_cap, 1.0 / max(len(unique_sectors), 1) + 1e-4)

    def _total_capacity(a_cap: float, s_cap: float) -> float:
        return sum(min(s_cap, cnt * a_cap) for cnt in sector_counts.values())

    if _total_capacity(eff_asset_cap, eff_sector_cap) < 1.0 + 1e-4:
        if sum(cnt * eff_asset_cap for cnt in sector_counts.values()) >= 1.0 + 1e-4:
            lo, hi = eff_sector_cap, 1.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if _total_capacity(eff_asset_cap, mid) >= 1.0 + 1e-4:
                    hi = mid
                else:
                    lo = mid
            eff_sector_cap = hi
        else:
            eff_asset_cap = min(1.0, 1.0 / n + 0.02)
            eff_sector_cap = min(1.0, max(eff_sector_cap, 1.0 / max(len(unique_sectors), 1) + 0.02))
            if _total_capacity(eff_asset_cap, eff_sector_cap) < 1.0 + 1e-4:
                eff_sector_cap = 1.0

    relaxed = (eff_asset_cap > req_asset_cap + 1e-6) or (eff_sector_cap > req_sector_cap + 1e-6)
    return min(eff_asset_cap, 1.0), min(eff_sector_cap, 1.0), relaxed


def enforce_weight_caps(
    weights: np.ndarray,
    tickers: list[str],
    sectors: dict[str, str],
    max_asset_weight: float,
    max_sector_weight: float,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float, float, bool]:
    """
    Iteratively project a portfolio weight vector onto the feasible simplex:
      - w_i >= 0, sum(w) = 1
      - w_i <= eff_asset_cap
      - sum_{i in sector s} w_i <= eff_sector_cap
    """
    n = len(tickers)
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    w = (w / w.sum()) if w.sum() > 0 else np.ones(n, dtype=float) / n

    eff_asset_cap, eff_sector_cap, caps_relaxed = compute_feasible_caps(
        tickers, sectors, max_asset_weight, max_sector_weight
    )

    unique_sectors = sorted(set(sectors.get(t, "Other") for t in tickers))
    sector_indices = {
        sec: [i for i, t in enumerate(tickers) if sectors.get(t, "Other") == sec]
        for sec in unique_sectors
    }

    for _ in range(max_iter):
        w = np.minimum(w, eff_asset_cap)

        for idx in sector_indices.values():
            sec_sum = float(w[idx].sum())
            if sec_sum > eff_sector_cap + tol:
                w[idx] *= eff_sector_cap / sec_sum

        deficit = 1.0 - float(w.sum())
        if abs(deficit) <= tol:
            break

        if deficit > 0:
            sec_room = {
                sec: max(0.0, eff_sector_cap - float(w[idx].sum()))
                for sec, idx in sector_indices.items()
            }
            room = np.zeros(n, dtype=float)
            for i, t in enumerate(tickers):
                sec = sectors.get(t, "Other")
                room[i] = min(max(0.0, eff_asset_cap - w[i]), sec_room[sec])

            eligible = room > tol
            if not np.any(eligible):
                break

            base = np.where(eligible, np.maximum(w, 1e-6), 0.0)
            base_sum = float(base.sum())
            if base_sum <= 0:
                break

            add = np.minimum(deficit * (base / base_sum), room)
            w += add
        else:
            w = w / w.sum()

    if w.sum() > 0:
        w = w / w.sum()
    return w, eff_asset_cap, eff_sector_cap, caps_relaxed


def optimize_portfolio_weights(
    returns_df: pd.DataFrame,
    sectors: dict[str, str],
    rf_rate: float = 0.025,
    max_asset_weight: float = 0.20,
    max_sector_weight: float = 0.25,
    blend_sharpe_ratio: float = 0.60,
) -> tuple[pd.Series, pd.Series, pd.Series, dict]:
    """
    Compute Constrained Max Sharpe (SLSQP) and Cap-Aware Inverse-Volatility Risk Parity weights,
    then blend and re-project to strictly enforce post-blend asset and sector caps.
    """
    tickers = list(returns_df.columns)
    n = len(tickers)

    raw_mu = returns_df.mean() * 252.0
    mu = 0.5 * raw_mu + 0.5 * float(raw_mu.mean())
    cov = returns_df.cov() * 252.0
    vols = np.sqrt(np.diag(cov.values))

    # 1. Cap-aware inverse-volatility Risk Parity baseline
    inv_vol = np.where(vols > 0, 1.0 / vols, 0.0)
    w_rp_raw = inv_vol / inv_vol.sum() if inv_vol.sum() > 0 else np.ones(n) / n
    w_rp, eff_asset_cap, eff_sector_cap, caps_relaxed = enforce_weight_caps(
        w_rp_raw, tickers, sectors, max_asset_weight, max_sector_weight
    )

    # 2. Constrained Maximum Sharpe via SLSQP
    unique_sectors = sorted(set(sectors.get(t, "Other") for t in tickers))

    def neg_sharpe(w: np.ndarray) -> float:
        port_ret = float(np.dot(w, mu.values))
        port_vol = float(np.sqrt(np.dot(w.T, np.dot(cov.values, w))))
        if port_vol <= 1e-8:
            return 1e6
        return -(port_ret - rf_rate) / port_vol

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for sec in unique_sectors:
        sec_idx = [i for i, t in enumerate(tickers) if sectors.get(t, "Other") == sec]
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, idx=sec_idx, cap=eff_sector_cap: cap - np.sum(w[idx]),
            }
        )

    bounds = [(0.0, eff_asset_cap) for _ in range(n)]
    w0 = w_rp.copy()

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-9},
    )
    w_sharpe = res.x if res.success else w_rp.copy()
    w_sharpe, _, _, _ = enforce_weight_caps(
        w_sharpe, tickers, sectors, eff_asset_cap, eff_sector_cap
    )

    # 3. Blend Constrained Max Sharpe with Risk Parity and enforce strict post-blend caps
    w_blend = blend_sharpe_ratio * w_sharpe + (1.0 - blend_sharpe_ratio) * w_rp
    w_target, _, _, _ = enforce_weight_caps(
        w_blend, tickers, sectors, eff_asset_cap, eff_sector_cap
    )

    def _stats(w: np.ndarray) -> dict:
        r = float(np.dot(w, mu.values))
        v = float(np.sqrt(np.dot(w.T, np.dot(cov.values, w))))
        s = (r - rf_rate) / v if v > 0 else np.nan
        return {"exp_return": r, "ann_vol": v, "sharpe": s}

    meta = {
        "optimizer_success": bool(res.success),
        "req_asset_cap": max_asset_weight,
        "req_sector_cap": max_sector_weight,
        "eff_asset_cap": eff_asset_cap,
        "eff_sector_cap": eff_sector_cap,
        "caps_relaxed": caps_relaxed,
        "target_stats": _stats(w_target),
        "sharpe_stats": _stats(w_sharpe),
        "rp_stats": _stats(w_rp),
    }

    return (
        pd.Series(w_target, index=tickers, name="target_weight"),
        pd.Series(w_sharpe, index=tickers, name="max_sharpe_weight"),
        pd.Series(w_rp, index=tickers, name="risk_parity_weight"),
        meta,
    )


def generate_portfolio_advice(
    db_path: str | Path = DB_PATH,
    scope: str = "ALL",
    display_currency: str = "THB",
    rf_rate: float = 0.025,
    max_asset_weight: float = 0.20,
    max_sector_weight: float = 0.25,
    rebalance_band: float = 0.02,
) -> tuple[pd.DataFrame, dict]:
    """Build multi-scope rebalancing recommendations in the selected reporting currency (THB or USD)."""
    scope = scope.upper()
    display_currency = display_currency.upper()
    if scope not in {"ALL", "TH", "US"}:
        raise ValueError(f"Unsupported scope '{scope}'. Expected ALL, TH, or US.")
    if display_currency not in {"THB", "USD"}:
        raise ValueError(f"Unsupported currency '{display_currency}'. Expected THB or USD.")

    con = duckdb.connect(str(db_path), read_only=True)
    pos_df = con.execute(
        "SELECT * FROM v_position_summary_scoped WHERE scope = ? ORDER BY value_thb DESC",
        [scope],
    ).df()

    if scope == "ALL":
        prices_df = con.execute("""
            SELECT trade_date, ticker, market, currency, close_price, adj_close, fx_rate_to_thb, usd_thb
            FROM v_aligned_prices
            ORDER BY trade_date, ticker
        """).df()
    else:
        prices_df = con.execute(
            """
            SELECT trade_date, ticker, market, currency, close_price, adj_close, fx_rate_to_thb, usd_thb
            FROM v_aligned_prices
            WHERE market = ?
            ORDER BY trade_date, ticker
            """,
            [scope],
        ).df()

    div_audit_df = con.execute("SELECT * FROM v_dividend_audit").df()
    con.close()

    if pos_df.empty:
        raise ValueError(f"No holdings available for scope '{scope}'.")

    # Build total-return price series per ticker in the selected reporting currency
    if display_currency == "USD":
        prices_df["tr_reporting"] = np.where(
            prices_df["currency"] == "USD",
            prices_df["adj_close"],
            prices_df["adj_close"] / prices_df["usd_thb"],
        )
        val_col = "value_usd"
    else:
        prices_df["tr_reporting"] = prices_df["adj_close"] * prices_df["fx_rate_to_thb"]
        val_col = "value_thb"

    piv = prices_df.pivot(index="trade_date", columns="ticker", values="tr_reporting").dropna()
    returns_df = piv.pct_change().dropna()

    tickers = [t for t in pos_df["ticker"].tolist() if t in returns_df.columns]
    returns_df = returns_df[tickers]
    sectors = dict(zip(pos_df["ticker"], pos_df["sector"]))

    w_target, w_sharpe, w_rp, meta = optimize_portfolio_weights(
        returns_df=returns_df,
        sectors=sectors,
        rf_rate=rf_rate,
        max_asset_weight=max_asset_weight,
        max_sector_weight=max_sector_weight,
    )

    tech_df = compute_technical_signals(prices_df)

    # Current portfolio expected stats on the same shrinkage basis
    raw_mu = returns_df.mean() * 252.0
    mu = 0.5 * raw_mu + 0.5 * float(raw_mu.mean())
    cov = returns_df.cov() * 252.0
    w_curr_map = dict(zip(pos_df["ticker"], pos_df["weight_pct"]))
    w_curr = np.array([w_curr_map[t] for t in tickers], dtype=float)
    curr_ret = float(np.dot(w_curr, mu.values))
    curr_vol = float(np.sqrt(np.dot(w_curr.T, np.dot(cov.values, w_curr))))
    meta["current_stats"] = {
        "exp_return": curr_ret,
        "ann_vol": curr_vol,
        "sharpe": (curr_ret - rf_rate) / curr_vol if curr_vol > 0 else np.nan,
    }

    total_value_display = float(pos_df[val_col].sum())
    df = pos_df[["ticker", "market", "sector", "value_thb", "value_usd", "weight_pct"]].copy()
    df = df.merge(tech_df, on="ticker", how="left")
    df = df.merge(
        div_audit_df[["ticker", "ttm_yield_pct", "regular_yield_pct", "audit_status"]],
        on="ticker",
        how="left",
    )

    df["target_weight"] = df["ticker"].map(w_target)
    df["max_sharpe_weight"] = df["ticker"].map(w_sharpe)
    df["risk_parity_weight"] = df["ticker"].map(w_rp)
    df["weight_diff"] = df["target_weight"] - df["weight_pct"]
    df["trade_value_thb"] = df["weight_diff"] * float(pos_df["value_thb"].sum())
    df["trade_value_usd"] = df["weight_diff"] * float(pos_df["value_usd"].sum())
    df["trade_value_display"] = df["weight_diff"] * total_value_display

    actions = []
    rationale = []
    for _, r in df.iterrows():
        diff = float(r["weight_diff"])
        rsi = float(r["rsi_14"])
        audit = str(r["audit_status"])

        if diff <= -rebalance_band:
            if rsi >= 65.0:
                actions.append("TRIM NOW")
                rationale.append(f"Overweight by {abs(diff)*100:.1f}% with elevated RSI ({rsi:.0f})")
            else:
                actions.append("GRADUAL TRIM")
                rationale.append(f"Overweight by {abs(diff)*100:.1f}% vs. risk-capped target")
        elif diff >= rebalance_band:
            if rsi <= 40.0:
                actions.append("STRONG BUY")
                rationale.append(f"Underweight by {diff*100:.1f}% near oversold RSI ({rsi:.0f})")
            elif rsi >= 70.0:
                actions.append("WAIT FOR DIP")
                rationale.append(f"Underweight by {diff*100:.1f}%, but RSI ({rsi:.0f}) is overbought")
            else:
                actions.append("ACCUMULATE (DCA)")
                rationale.append(f"Underweight by {diff*100:.1f}% with neutral momentum")
        else:
            actions.append("HOLD")
            note = f"Within +/-{rebalance_band*100:.0f}% target band"
            if "Special" in audit:
                note += " (watch special dividend distortion)"
            rationale.append(note)

    df["action"] = actions
    df["rationale"] = rationale
    df = df.sort_values("weight_diff", ascending=True).reset_index(drop=True)
    meta["scope"] = scope
    meta["display_currency"] = display_currency
    meta["total_value_display"] = total_value_display
    return df, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-scope Quant Portfolio Advisor")
    parser.add_argument("--scope", choices=["ALL", "TH", "US"], default="ALL")
    parser.add_argument("--currency", choices=["THB", "USD"], default="THB")
    parser.add_argument("--asset-cap", type=float, default=0.20)
    parser.add_argument("--sector-cap", type=float, default=0.25)
    args = parser.parse_args()

    advice_df, meta = generate_portfolio_advice(
        scope=args.scope,
        display_currency=args.currency,
        max_asset_weight=args.asset_cap,
        max_sector_weight=args.sector_cap,
    )
    c = meta["current_stats"]
    t = meta["target_stats"]
    ccy = meta["display_currency"]

    print(f"=== Quant Portfolio Advisor | Scope: {meta['scope']} | Currency: {ccy} ===")
    print(f"Optimizer Converged : {meta['optimizer_success']}")
    relax_note = " (auto-relaxed for feasibility)" if meta["caps_relaxed"] else ""
    print(
        f"Effective Caps      : Asset <= {meta['eff_asset_cap']*100:.1f}% | "
        f"Sector <= {meta['eff_sector_cap']*100:.1f}%{relax_note}"
    )
    print(
        f"Current Portfolio   : Exp Return {c['exp_return']*100:+.2f}% | "
        f"Vol {c['ann_vol']*100:.2f}% | Sharpe {c['sharpe']:.2f}"
    )
    print(
        f"Target Portfolio    : Exp Return {t['exp_return']*100:+.2f}% | "
        f"Vol {t['ann_vol']*100:.2f}% | Sharpe {t['sharpe']:.2f}"
    )
    print("\n--- Rebalancing Plan ---")
    cols = [
        "ticker",
        "sector",
        "weight_pct",
        "target_weight",
        "weight_diff",
        "trade_value_display",
        "rsi_14",
        "trend_regime",
        "action",
    ]
    display_df = advice_df[cols].copy()
    for col in ["weight_pct", "target_weight", "weight_diff"]:
        display_df[col] = (display_df[col] * 100).round(2)
    display_df["trade_value_display"] = display_df["trade_value_display"].round(2 if ccy == "USD" else 0)
    display_df = display_df.rename(columns={"trade_value_display": f"trade_{ccy.lower()}"})
    print(display_df.to_string(index=False))

    print("\n--- Post-Blend Sector Weights ---")
    sec_summary = (
        advice_df.groupby("sector", as_index=False)[["weight_pct", "target_weight"]]
        .sum()
        .sort_values("target_weight", ascending=False)
    )
    sec_summary["weight_pct"] = (sec_summary["weight_pct"] * 100).round(2)
    sec_summary["target_weight"] = (sec_summary["target_weight"] * 100).round(2)
    print(sec_summary.to_string(index=False))