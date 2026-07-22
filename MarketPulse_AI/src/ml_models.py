"""
MarketPulse AI - Machine Learning module.

1) build_features(): merges daily aggregated news sentiment with stock returns
2) sentiment_return_correlation(): Pearson correlation per ticker
3) train_movement_classifier(): RandomForest predicting next-day up/down from sentiment
4) forecast_sentiment_trend(): simple linear trend projection for sector sentiment
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LinearRegression


def daily_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate news sentiment to one row per (ticker, date)."""
    if news_df.empty:
        return pd.DataFrame(columns=["ticker", "date", "avg_sentiment", "news_count",
                                      "positive_count", "negative_count"])
    df = news_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    grouped = df.groupby(["ticker", "date"]).agg(
        avg_sentiment=("sentiment_score", "mean"),
        news_count=("headline", "count"),
        positive_count=("sentiment_label", lambda s: (s == "Positive").sum()),
        negative_count=("sentiment_label", lambda s: (s == "Negative").sum()),
    ).reset_index()
    return grouped


def build_features(news_df: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
    """Merge daily sentiment with same-day and next-day returns for modelling."""
    sent = daily_sentiment(news_df)
    prices = prices_df.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    merged = pd.merge(prices, sent, on=["ticker", "date"], how="left")
    merged[["avg_sentiment", "news_count", "positive_count", "negative_count"]] = \
        merged[["avg_sentiment", "news_count", "positive_count", "negative_count"]].fillna(0)

    merged = merged.sort_values(["ticker", "date"])
    merged["next_return"] = merged.groupby("ticker")["daily_return"].shift(-1)
    merged["next_up"] = (merged["next_return"] > 0).astype(int)
    return merged


def sentiment_return_correlation(features_df: pd.DataFrame) -> pd.DataFrame:
    """Correlation between same-day sentiment and same-day return, per ticker."""
    rows = []
    for ticker, grp in features_df.groupby("ticker"):
        if grp["avg_sentiment"].std() == 0 or len(grp) < 5:
            corr = np.nan
        else:
            corr = grp["avg_sentiment"].corr(grp["daily_return"])
        rows.append({"ticker": ticker, "correlation": round(corr, 3) if pd.notna(corr) else None})
    return pd.DataFrame(rows)


def train_movement_classifier(features_df: pd.DataFrame):
    """
    Train a RandomForest to predict whether the NEXT day's return will be positive,
    using today's sentiment + volume features. Returns (model, accuracy, feature_cols)
    or (None, None, None) if not enough data.
    """
    data = features_df.dropna(subset=["next_up"]).copy()
    feature_cols = ["avg_sentiment", "news_count", "positive_count", "negative_count",
                     "daily_return", "volume"]
    data = data.dropna(subset=feature_cols)

    if len(data) < 40:
        return None, None, feature_cols

    X = data[feature_cols]
    y = data["next_up"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if y.nunique() > 1 else None
    )
    model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return model, round(acc, 3), feature_cols


def forecast_sentiment_trend(daily_sent_df: pd.DataFrame, periods_ahead: int = 7):
    """
    Simple linear regression forecast of average sentiment over the next N days,
    given a time series of (date, avg_sentiment).
    """
    df = daily_sent_df.copy().sort_values("date")
    if len(df) < 5:
        return pd.DataFrame(columns=["date", "predicted_sentiment"])

    df["t"] = np.arange(len(df))
    model = LinearRegression()
    model.fit(df[["t"]], df["avg_sentiment"])

    future_t = np.arange(len(df), len(df) + periods_ahead)
    preds = model.predict(future_t.reshape(-1, 1))

    last_date = df["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=periods_ahead)
    return pd.DataFrame({"date": future_dates, "predicted_sentiment": np.clip(preds, -1, 1)})
