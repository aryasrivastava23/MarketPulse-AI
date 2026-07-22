"""
MarketPulse AI - Data loading pipeline.

Ties everything together:
  1. Get raw data (sample generator OR live fetcher)
  2. Run NLP sentiment analysis + company extraction on every headline
  3. Load into SQLite

Run directly:  python src/load_data.py
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_MODE, DATA_DIR
from src import database
from src.nlp_engine import analyze_sentiment, extract_companies


def enrich_news_with_nlp(news_df: pd.DataFrame) -> pd.DataFrame:
    df = news_df.copy()
    scores, labels, tickers = [], [], []
    for _, row in df.iterrows():
        score, label = analyze_sentiment(row["headline"])
        scores.append(score)
        labels.append(label)
        if pd.isna(row.get("ticker")) or not row.get("ticker"):
            found = extract_companies(row["headline"])
            tickers.append(found[0] if found else None)
        else:
            tickers.append(row["ticker"])
    df["sentiment_score"] = scores
    df["sentiment_label"] = labels
    df["ticker"] = tickers
    return df[["ticker", "date", "headline", "source", "sentiment_score", "sentiment_label"]]


def run(mode: str = None):
    mode = mode or DATA_MODE
    print(f"Loading data in '{mode}' mode...")

    if mode == "live":
        from src.data_fetcher import fetch_live_prices, fetch_live_news
        prices_df = fetch_live_prices()
        news_df = fetch_live_news()
    else:
        from src.generate_sample_data import main as generate_sample
        prices_df, news_df = generate_sample()

    news_df = enrich_news_with_nlp(news_df)

    database.init_db()
    database.clear_all_data()
    database.bulk_insert_prices(prices_df[["ticker", "date", "open", "high", "low",
                                            "close", "volume", "daily_return"]])
    database.bulk_insert_news(news_df)

    n_prices, n_news = database.row_count()
    print(f"Loaded {n_prices} price rows and {n_news} news rows into the database.")
    return prices_df, news_df


if __name__ == "__main__":
    run()
