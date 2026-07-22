"""
MarketPulse AI - Sample data generator.

Creates a realistic, fully-offline dataset:
  - 120 days of OHLCV stock prices per company (random-walk with per-sector drift)
  - Financial news headlines (template + event based) with genuine sentiment variety

This lets the whole app run with zero API keys and zero internet connection.
Run directly:  python src/generate_sample_data.py
"""
import sys
import random
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import COMPANIES, HISTORY_DAYS, DATA_DIR

random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------- headlines
POSITIVE_TEMPLATES = [
    "{company} beats quarterly earnings estimates, shares surge",
    "{company} stock rallies after strong revenue growth",
    "Analysts upgrade {company} citing bullish outlook",
    "{company} announces record profits for the quarter",
    "{company} shares jump on positive guidance",
    "{company} unveils breakthrough product, investors cheer",
    "{company} stock hits new high amid growing demand",
    "{company} reports better-than-expected sales figures",
    "Wall Street turns bullish on {company} after strong results",
    "{company} expands into new markets, boosting investor confidence",
]
NEGATIVE_TEMPLATES = [
    "{company} stock plunges after disappointing earnings",
    "{company} shares fall as sales miss expectations",
    "Analysts downgrade {company} amid weakening demand",
    "{company} faces regulatory probe, stock drops",
    "{company} announces layoffs, shares slide",
    "{company} recalls product after safety concerns",
    "{company} stock tumbles on supply chain warning",
    "Investors dump {company} shares after weak guidance",
    "{company} hit by lawsuit, stock declines sharply",
    "{company} stock sinks amid growing competition fears",
]
NEUTRAL_TEMPLATES = [
    "{company} to present at upcoming investor conference",
    "{company} announces new board member appointment",
    "{company} schedules quarterly earnings call for next week",
    "{company} maintains current dividend policy",
    "{company} releases annual sustainability report",
    "{company} stock trades flat in quiet session",
    "Analysts maintain neutral rating on {company}",
    "{company} confirms previously announced guidance",
]

SECTOR_HEADLINES = {
    "Banking": [
        "Banking sector sentiment mixed as rate outlook shifts",
        "Regional banks show resilience despite rate pressure",
    ],
    "Technology": [
        "Tech stocks rally on AI optimism across the sector",
        "Chip sector faces headwinds from export restrictions",
    ],
    "Automotive": [
        "EV makers face pricing pressure amid slowing demand",
    ],
    "E-Commerce": [
        "E-commerce sector sees strong holiday season forecasts",
    ],
}


def _daily_headline_count():
    # Most days: 0-3 headlines. Occasionally a busy news day.
    return np.random.choice([0, 1, 1, 2, 2, 3, 4], p=[0.15, 0.25, 0.2, 0.15, 0.12, 0.08, 0.05])


def generate_news(dates):
    rows = []
    for ticker, meta in COMPANIES.items():
        company = meta["name"].replace(" Inc.", "").replace(" Corp.", "").replace(".com Inc.", "")
        for date in dates:
            n = _daily_headline_count()
            for _ in range(n):
                bucket = np.random.choice(["pos", "neg", "neu"], p=[0.38, 0.32, 0.30])
                if bucket == "pos":
                    template = random.choice(POSITIVE_TEMPLATES)
                elif bucket == "neg":
                    template = random.choice(NEGATIVE_TEMPLATES)
                else:
                    template = random.choice(NEUTRAL_TEMPLATES)
                headline = template.format(company=company)
                rows.append({
                    "ticker": ticker,
                    "date": date.strftime("%Y-%m-%d"),
                    "headline": headline,
                    "source": random.choice(["Reuters", "Bloomberg", "CNBC", "MarketWatch", "Yahoo Finance"]),
                })
    # A handful of sector-wide headlines (no single ticker; company extraction will assign later)
    for date in dates:
        if np.random.rand() < 0.1:
            sector = random.choice(list(SECTOR_HEADLINES.keys()))
            headline = random.choice(SECTOR_HEADLINES[sector])
            rows.append({
                "ticker": None,
                "date": date.strftime("%Y-%m-%d"),
                "headline": headline,
                "source": random.choice(["Reuters", "Bloomberg", "CNBC"]),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ prices
STARTING_PRICES = {
    "AAPL": 190, "MSFT": 420, "GOOGL": 165, "AMZN": 180, "META": 470,
    "NVDA": 120, "TSLA": 250, "JPM": 205, "BAC": 40, "GS": 460,
}
SECTOR_DRIFT = {"Technology": 0.0009, "Banking": 0.0003, "Automotive": 0.0002, "E-Commerce": 0.0006}
SECTOR_VOL = {"Technology": 0.020, "Banking": 0.014, "Automotive": 0.032, "E-Commerce": 0.021}


def generate_prices(dates):
    rows = []
    for ticker, meta in COMPANIES.items():
        price = STARTING_PRICES[ticker]
        drift = SECTOR_DRIFT[meta["sector"]]
        vol = SECTOR_VOL[meta["sector"]]
        prev_close = price
        for date in dates:
            change = np.random.normal(drift, vol)
            open_p = prev_close * (1 + np.random.normal(0, vol * 0.2))
            close_p = open_p * (1 + change)
            high_p = max(open_p, close_p) * (1 + abs(np.random.normal(0, vol * 0.3)))
            low_p = min(open_p, close_p) * (1 - abs(np.random.normal(0, vol * 0.3)))
            volume = int(np.random.normal(5_000_000, 1_500_000))
            volume = max(volume, 500_000)
            daily_return = (close_p - prev_close) / prev_close

            rows.append({
                "ticker": ticker,
                "date": date.strftime("%Y-%m-%d"),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": volume,
                "daily_return": round(daily_return, 5),
            })
            prev_close = close_p
    return pd.DataFrame(rows)


def build_date_range():
    end = datetime.today().date()
    start = end - timedelta(days=HISTORY_DAYS)
    all_days = pd.date_range(start, end, freq="D")
    business_days = [d for d in all_days if d.weekday() < 5]  # Mon-Fri only
    return business_days


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dates = build_date_range()

    prices_df = generate_prices(dates)
    news_df = generate_news(dates)

    prices_df.to_csv(DATA_DIR / "sample_stocks.csv", index=False)
    news_df.to_csv(DATA_DIR / "sample_news.csv", index=False)

    print(f"Generated {len(prices_df)} price rows for {len(COMPANIES)} companies "
          f"over {len(dates)} business days.")
    print(f"Generated {len(news_df)} news headlines.")
    print(f"Files saved to: {DATA_DIR}")
    return prices_df, news_df


if __name__ == "__main__":
    main()
