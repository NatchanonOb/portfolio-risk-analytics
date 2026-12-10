import argparse
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

PERSONAL_LEDGER = DATA_DIR / "my_transactions.csv"
SAMPLE_LEDGER = DATA_DIR / "transactions.csv"
PERSONAL_PORTFOLIO = DATA_DIR / "my_portfolio.csv"
SAMPLE_PORTFOLIO = DATA_DIR / "portfolio.csv"

LEDGER_COLUMNS = ["trade_date", "ticker", "market", "currency", "action", "shares", "price", "fee"]
REALIZED_COLUMNS = [
    "trade_date",
    "ticker",
    "market",
    "currency",
    "shares_sold",
    "sell_price",
    "cost_basis",
    "realized_pnl",
]


def _empty_df(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def compute_holdings_from_ledger(
    ledger_df: pd.DataFrame | None,
    opening_holdings: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute open positions (Weighted Average Cost) and realized P&L from opening holdings + trades."""
    positions: dict[str, dict] = {}

    if opening_holdings is not None and not opening_holdings.empty:
        for _, row in opening_holdings.iterrows():
            ticker = str(row["ticker"]).strip()
            positions[ticker] = {
                "ticker": ticker,
                "market": row["market"],
                "currency": row["currency"],
                "shares": float(row["shares"]),
                "avg_cost": float(row["avg_cost"]),
            }

    realized_rows: list[dict] = []

    if ledger_df is not None and not ledger_df.empty:
        required = {"trade_date", "ticker", "market", "currency", "action", "shares", "price"}
        missing = required - set(ledger_df.columns)
        if missing:
            raise ValueError(f"Transaction ledger is missing required columns: {missing}")

        df = ledger_df.copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["action"] = df["action"].astype(str).str.upper().str.strip()
        if "fee" not in df.columns:
            df["fee"] = 0.0
        df["fee"] = df["fee"].fillna(0.0).astype(float)
        df["shares"] = df["shares"].astype(float)
        df["price"] = df["price"].astype(float)

        # Process BUY before SELL on the same date to prevent transient negative share balances
        action_order = {"BUY": 0, "SELL": 1}
        df["_ord"] = df["action"].map(action_order).fillna(2)
        df = df.sort_values(["trade_date", "_ord"]).reset_index(drop=True)

        for _, row in df.iterrows():
            ticker = str(row["ticker"]).strip()
            act = row["action"]
            qty = row["shares"]
            px = row["price"]
            fee = row["fee"]

            if qty <= 0:
                raise ValueError(f"Share quantity must be positive for {ticker} on {row['trade_date'].date()}")

            if ticker not in positions:
                positions[ticker] = {
                    "ticker": ticker,
                    "market": row["market"],
                    "currency": row["currency"],
                    "shares": 0.0,
                    "avg_cost": 0.0,
                }

            pos = positions[ticker]
            if act == "BUY":
                prev_cost = pos["shares"] * pos["avg_cost"]
                new_shares = pos["shares"] + qty
                new_cost = prev_cost + (qty * px) + fee
                pos["shares"] = new_shares
                pos["avg_cost"] = new_cost / new_shares
            elif act == "SELL":
                if qty > pos["shares"] + 1e-6:
                    raise ValueError(
                        f"Oversell detected for {ticker} on {row['trade_date'].date()}: "
                        f"attempting to sell {qty} shares while holding {pos['shares']:.6f}"
                    )
                pnl = (px - pos["avg_cost"]) * qty - fee
                realized_rows.append(
                    {
                        "trade_date": row["trade_date"].date(),
                        "ticker": ticker,
                        "market": pos["market"],
                        "currency": pos["currency"],
                        "shares_sold": round(qty, 6),
                        "sell_price": round(px, 4),
                        "cost_basis": round(pos["avg_cost"], 4),
                        "realized_pnl": round(pnl, 2),
                    }
                )
                pos["shares"] = max(0.0, pos["shares"] - qty)
                if pos["shares"] <= 1e-8:
                    pos["shares"] = 0.0
                    pos["avg_cost"] = 0.0
            else:
                raise ValueError(f"Unsupported action '{act}' for {ticker}. Expected BUY or SELL.")

    open_rows = [
        {
            "ticker": p["ticker"],
            "market": p["market"],
            "currency": p["currency"],
            "shares": round(p["shares"], 6),
            "avg_cost": round(p["avg_cost"], 4),
        }
        for p in positions.values()
        if p["shares"] > 1e-8
    ]

    holdings_df = pd.DataFrame(open_rows, columns=["ticker", "market", "currency", "shares", "avg_cost"])
    holdings_df = holdings_df.sort_values(["market", "ticker"], ascending=[False, True]).reset_index(drop=True)
    realized_df = pd.DataFrame(realized_rows, columns=REALIZED_COLUMNS) if realized_rows else _empty_df(REALIZED_COLUMNS)
    return holdings_df, realized_df


def sync_portfolio_from_ledger() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """
    Resolve active holdings using a Baseline + Delta model:
    - Personal mode (local): start from data/my_portfolio.csv and replay trades in data/my_transactions.csv.
    - Public mode (GitHub / Cloud): replay data/transactions.csv, or fall back to data/portfolio.csv.
    """
    if PERSONAL_PORTFOLIO.exists() or PERSONAL_LEDGER.exists():
        opening_df = pd.read_csv(PERSONAL_PORTFOLIO) if PERSONAL_PORTFOLIO.exists() else None
        ledger_df = pd.read_csv(PERSONAL_LEDGER) if PERSONAL_LEDGER.exists() else _empty_df(LEDGER_COLUMNS)

        holdings_df, realized_df = compute_holdings_from_ledger(ledger_df, opening_holdings=opening_df)
        src_parts = []
        if PERSONAL_PORTFOLIO.exists():
            src_parts.append("data/my_portfolio.csv")
        if PERSONAL_LEDGER.exists():
            src_parts.append(f"data/my_transactions.csv ({len(ledger_df)} trades)")
        return holdings_df, ledger_df, realized_df, " + ".join(src_parts)

    if SAMPLE_LEDGER.exists():
        ledger_df = pd.read_csv(SAMPLE_LEDGER)
        holdings_df, realized_df = compute_holdings_from_ledger(ledger_df)
        return holdings_df, ledger_df, realized_df, f"data/transactions.csv ({len(ledger_df)} trades)"

    return pd.read_csv(SAMPLE_PORTFOLIO), _empty_df(LEDGER_COLUMNS), _empty_df(REALIZED_COLUMNS), "data/portfolio.csv"


def init_empty_personal_ledger(overwrite: bool = False) -> Path:
    """Create an empty header-only data/my_transactions.csv for logging future trades."""
    if PERSONAL_LEDGER.exists() and not overwrite:
        raise FileExistsError(f"{PERSONAL_LEDGER} already exists. Pass --force to overwrite.")
    pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(PERSONAL_LEDGER, index=False)
    return PERSONAL_LEDGER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build portfolio holdings from baseline + transaction ledger.")
    parser.add_argument(
        "--init-empty",
        action="store_true",
        help="Create an empty header-only data/my_transactions.csv for future trades",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing personal ledger on --init-empty")
    args = parser.parse_args()

    if args.init_empty:
        out_path = init_empty_personal_ledger(overwrite=args.force)
        print(f"Created empty personal ledger at: {out_path}")

    holdings, _, realized, source = sync_portfolio_from_ledger()
    print(f"Active portfolio source: {source}\n")
    print("--- Current Holdings (Weighted Average Cost) ---")
    print(holdings.to_string(index=False))
    if not realized.empty:
        print("\n--- Realized P&L Events ---")
        print(realized.to_string(index=False))