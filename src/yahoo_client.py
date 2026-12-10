import time
import pandas as pd
import requests

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0"})


def fetch_history(symbol: str, period: str = "3y", pause_sec: float = 0.25) -> pd.DataFrame:
    """Fetch daily Close, Adjusted Close, Volume, and Dividend history via Yahoo Finance Chart API (v8)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": period, "interval": "1d", "events": "div"}

    resp = SESSION.get(url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    results = payload.get("chart", {}).get("result")
    if not results:
        return pd.DataFrame()

    res = results[0]
    timestamps = res.get("timestamp") or []
    if not timestamps:
        return pd.DataFrame()

    meta = res.get("meta", {})
    tz_name = meta.get("exchangeTimezoneName", "UTC")

    dt_utc = pd.to_datetime(timestamps, unit="s", utc=True)
    try:
        trade_dates = dt_utc.tz_convert(tz_name).tz_localize(None).date
    except Exception:
        trade_dates = dt_utc.tz_localize(None).date

    indicators = res.get("indicators", {})
    quote = (indicators.get("quote") or [{}])[0]
    adj_list = indicators.get("adjclose") or []
    adj_close = adj_list[0].get("adjclose") if adj_list else quote.get("close")

    df = pd.DataFrame(
        {
            "trade_date": trade_dates,
            "ticker": symbol,
            "close_price": quote.get("close"),
            "adj_close": adj_close,
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["close_price"]).copy()
    df["adj_close"] = df["adj_close"].fillna(df["close_price"])
    df["volume"] = df["volume"].fillna(0).astype("int64")

    # Map dividend payouts to each exchange's local trading date
    div_events = (res.get("events") or {}).get("dividends") or {}
    div_map = {}
    for ev in div_events.values():
        ev_ts = pd.to_datetime(ev["date"], unit="s", utc=True)
        try:
            ev_date = ev_ts.tz_convert(tz_name).tz_localize(None).date()
        except Exception:
            ev_date = ev_ts.tz_localize(None).date()
        div_map[ev_date] = div_map.get(ev_date, 0.0) + float(ev.get("amount", 0.0))

    df["dividends"] = df["trade_date"].map(div_map).fillna(0.0)
    # Deduplicate trading dates in case an intraday quote shares the same date
    df = df.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    if pause_sec > 0:
        time.sleep(pause_sec)
    return df