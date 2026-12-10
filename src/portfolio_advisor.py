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


def enforce_weight_caps(
    weights: np.ndarray,
    tickers: list[str],
    sectors: dict[str, str],
    max_asset_weight: float,
    max_sector_weight: float,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float, float]:
    """
    Iteratively project a portfolio weight vector onto the feasible simplex:
      - w_i >= 0, sum(w) = 1
      - w_i <= eff_asset_cap
      - sum_{i in sector s} w_i <= eff_sector_cap
    """
    n = len(tickers)
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    w = (w / w.sum()) if w.sum() > 0 else np.ones(n, dtype=float) / n

    unique_sectors = sorted(set(sectors.get(t, "Other") for t in tickers))
    sector_indices = {
        sec: [i for i, t in enumerate(tickers) if sectors.get(t, "Other") == sec]
        for sec in unique_sectors
    }

    # Relax caps only if mathematically infeasible for small universes
    eff_asset_cap = max(max_asset_weight, 1.0 / n + 1e-6)
    eff_sector_cap = max(max_sector_weight, 1.0 / max(len(unique_sectors), 1) + 1e-6)

    total_cap = sum(min(eff_sector_cap, len(idx) * eff_asset_cap) for idx in sector_indices.values())
    if total_cap < 1.0 - 1e-6:
        eff_sector_cap = 1.0
        eff_asset_cap = max(eff_asset_cap, 1.0 / n + 1e-6)

    for _ in range(max_iter):
        # 1. Clip individual asset weights
        w = np.minimum(w, eff_asset_cap)

        # 2. Scale down any sector exceeding the sector cap
        for idx in sector_indices.values():
            sec_sum = float(w[idx].sum())
            if sec_sum > eff_sector_cap + tol:
                w[idx] *= eff_sector_cap / sec_sum

        # 3. Redistribute remaining weight to uncapped assets in uncapped sectors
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
    return w, eff_asset_cap, eff_sector_cap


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

    # Shrink historical annualized returns toward the cross-sectional mean to curb overfitting
    raw_mu = returns_df.mean() * 252.0
    mu = 0.5 * raw_mu + 0.5 * float(raw_mu.mean())
    cov = returns_df.cov() * 252.0
    vols = np.sqrt(np.diag(cov.values))

    # 1. Inverse-volatility Risk Parity baseline (projected onto asset & sector caps)
    inv_vol = np.where(vols > 0, 1.0 / vols, 0.0)
    w_rp_raw = inv_vol / inv_vol.sum() if inv_vol.sum() > 0 else np.ones(n) / n
    w_rp, eff_asset_cap, eff_sector_cap = enforce_weight_caps(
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
    w_sharpe, _, _ = enforce_weight_caps(
        w_sharpe, tickers, sectors, eff_asset_cap, eff_sector_cap
    )

    # 3. Blend Constrained Max Sharpe with Risk Parity and enforce strict post-blend caps
    w_blend = blend_sharpe_ratio * w_sharpe + (1.0 - blend_sharpe_ratio) * w_rp
    w_target, _, _ = enforce_weight_caps(
        w_blend, tickers, sectors, eff_asset_cap, eff_sector_cap
    )

    def _stats(w: np.ndarray) -> dict:
        r = float(np.dot(w, mu.values))
        v = float(np.sqrt(np.dot(w.T, np.dot(cov.values, w))))
        s = (r - rf_rate) / v if v > 0 else np.nan
        return {"exp_return": r, "ann_vol": v, "sharpe": s}

    meta = {
        "optimizer_success": bool(res.success),
        "eff_asset_cap": eff_asset_cap,
        "eff_sector_cap": eff_sector_cap,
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
    rf_rate: float = 0.025,
    max_asset_weight: float = 0.20,
    max_sector_weight: float = 0.25,
    rebalance_band: float = 0.02,
) -> tuple[pd.DataFrame, dict]:
    """Build end-to-end rebalancing recommendations combining quant weights, technicals, and dividend audit."""
    con = duckdb.connect(str(db_path), read_only=True)
    pos_df = con.execute("SELECT * FROM v_position_summary").df()
    prices_df = con.execute("""
        SELECT trade_date, ticker, close_price, adj_close, fx_rate_to_thb
        FROM v_aligned_prices
        ORDER BY trade_date, ticker
    """).df()
    div_audit_df = con.execute("SELECT * FROM v_dividend_audit").df()
    con.close()

    # Build THB total-return matrix per ticker
    prices_df["tr_thb"] = prices_df["adj_close"] * prices_df["fx_rate_to_thb"]
    piv = prices_df.pivot(index="trade_date", columns="ticker", values="tr_thb").dropna()
    returns_df = piv.pct_change().dropna()

    # Align ticker order with current holdings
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

    total_value_thb = float(pos_df["value_thb"].sum())
    df = pos_df[["ticker", "market", "sector", "value_thb", "weight_pct"]].copy()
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
    df["trade_value_thb"] = df["weight_diff"] * total_value_thb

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
            note = "Within +/-2% target band"
            if "Special" in audit:
                note += " (watch special dividend distortion)"
            rationale.append(note)

    df["action"] = actions
    df["rationale"] = rationale
    df = df.sort_values("weight_diff", ascending=True).reset_index(drop=True)
    meta["total_value_thb"] = total_value_thb
    return df, meta


if __name__ == "__main__":
    advice_df, meta = generate_portfolio_advice()
    c = meta["current_stats"]
    t = meta["target_stats"]

    print("=== Quant Portfolio Advisor (Constrained Max Sharpe + Risk Parity) ===")
    print(f"Optimizer Converged : {meta['optimizer_success']}")
    print(
        f"Effective Caps      : Asset <= {meta['eff_asset_cap']*100:.1f}% | "
        f"Sector <= {meta['eff_sector_cap']*100:.1f}%"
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
        "trade_value_thb",
        "rsi_14",
        "trend_regime",
        "action",
    ]
    display_df = advice_df[cols].copy()
    for col in ["weight_pct", "target_weight", "weight_diff"]:
        display_df[col] = (display_df[col] * 100).round(2)
    display_df["trade_value_thb"] = display_df["trade_value_thb"].round(0)
    print(display_df.to_string(index=False))

    print("\n--- Post-Blend Sector Weights (Strictly Enforced) ---")
    sec_summary = (
        advice_df.groupby("sector", as_index=False)[["weight_pct", "target_weight"]]
        .sum()
        .sort_values("target_weight", ascending=False)
    )
    sec_summary["weight_pct"] = (sec_summary["weight_pct"] * 100).round(2)
    sec_summary["target_weight"] = (sec_summary["target_weight"] * 100).round(2)
    print(sec_summary.to_string(index=False))