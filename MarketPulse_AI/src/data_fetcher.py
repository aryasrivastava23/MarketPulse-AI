"""
MarketPulse AI - Live data fetcher (OPTIONAL).

Only used when DATA_MODE=live in .env. Requires internet access.
Falls back gracefully with clear errors if yfinance/NewsAPI are unreachable
or NEWSAPI_KEY is missing -- the app should always suggest sample mode instead.
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import COMPANIES, NEWSAPI_KEY, HISTORY_DAYS


def fetch_live_prices(tickers=None, days=HISTORY_DAYS) -> pd.DataFrame:
    """Fetch historical OHLCV data via yfinance for the given tickers."""
    import yfinance as yf

    tickers = tickers or list(COMPANIES.keys())
    end = datetime.today()
    start = end - timedelta(days=days)

    rows = []
    for ticker in tickers:
        hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
        if hist.empty:
            continue
        hist = hist.reset_index()
        hist["daily_return"] = hist["Close"].pct_change()
        for _, r in hist.iterrows():
            rows.append({
                "ticker": ticker,
                "date": r["Date"].strftime("%Y-%m-%d"),
                "open": round(float(r["Open"]), 2),
                "high": round(float(r["High"]), 2),
                "low": round(float(r["Low"]), 2),
                "close": round(float(r["Close"]), 2),
                "volume": int(r["Volume"]),
                "daily_return": round(float(r["daily_return"]), 5) if pd.notna(r["daily_return"]) else 0.0,
            })
    return pd.DataFrame(rows)


def fetch_live_news(tickers=None, days=7) -> pd.DataFrame:
    """Fetch recent headlines via NewsAPI.org for each company name."""
    if not NEWSAPI_KEY:
        raise RuntimeError("NEWSAPI_KEY is not set in .env — set it or use DATA_MODE=sample.")

    tickers = tickers or list(COMPANIES.keys())
    from_date = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")

    rows = []
    for ticker in tickers:
        name = COMPANIES[ticker]["name"]
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": name,
                "from": from_date,
                "sortBy": "publishedAt",
                "language": "en",
                "apiKey": NEWSAPI_KEY,
                "pageSize": 20,
            },
            timeout=15,
        )
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        for a in articles:
            rows.append({
                "ticker": ticker,
                "date": a["publishedAt"][:10],
                "headline": a["title"],
                "source": a.get("source", {}).get("name", "Unknown"),
            })
    return pd.DataFrame(rows)
