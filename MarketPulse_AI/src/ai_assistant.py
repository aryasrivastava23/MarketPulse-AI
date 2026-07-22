"""
MarketPulse AI - AI Financial Assistant.

Answers questions like:
  - "Why did Tesla stock fall?"
  - "Summarize today's banking news."
  - "How is Apple doing this week?"

Works fully offline using a rule-based intent parser + the local news/price
database. If ANTHROPIC_API_KEY or OPENAI_API_KEY is set in .env, it will use
that LLM to turn the same retrieved data into a more natural-language answer
(a simple, robust "retrieval augmented generation" pattern).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import COMPANIES, ANTHROPIC_API_KEY, OPENAI_API_KEY

FALL_WORDS = ["fall", "fell", "drop", "down", "plunge", "decline", "sink", "slide", "tumble"]
RISE_WORDS = ["rise", "rose", "up", "surge", "gain", "rally", "jump", "climb"]
SUMMARY_WORDS = ["summarize", "summary", "recap", "overview"]


def _find_ticker_in_question(question: str):
    q_low = question.lower()
    for ticker, meta in COMPANIES.items():
        for alias in meta["aliases"]:
            if alias in q_low:
                return ticker
    return None


def _find_sector_in_question(question: str):
    q_low = question.lower()
    sectors = set(v["sector"] for v in COMPANIES.values())
    for sector in sectors:
        if sector.lower() in q_low:
            return sector
    return None


def _company_recent_summary(ticker, news_df, prices_df, days=7):
    news = news_df[news_df["ticker"] == ticker].sort_values("date")
    prices = prices_df[prices_df["ticker"] == ticker].sort_values("date")

    if prices.empty:
        return f"I don't have price data for {COMPANIES.get(ticker, {}).get('name', ticker)} yet."

    recent_prices = prices.tail(days)
    price_change = recent_prices["close"].iloc[-1] - recent_prices["close"].iloc[0]
    pct_change = (price_change / recent_prices["close"].iloc[0]) * 100

    recent_news = news.tail(days * 3)
    pos = (recent_news["sentiment_label"] == "Positive").sum()
    neg = (recent_news["sentiment_label"] == "Negative").sum()

    name = COMPANIES.get(ticker, {}).get("name", ticker)
    direction = "risen" if pct_change > 0 else "fallen"

    lines = [
        f"**{name} ({ticker})** has {direction} {abs(pct_change):.2f}% over the last {days} trading days "
        f"(from ${recent_prices['close'].iloc[0]:.2f} to ${recent_prices['close'].iloc[-1]:.2f}).",
        f"News sentiment in that window: {pos} positive vs {neg} negative headlines "
        f"out of {len(recent_news)} total.",
    ]

    top_neg = recent_news[recent_news["sentiment_label"] == "Negative"].sort_values(
        "sentiment_score").head(2)
    top_pos = recent_news[recent_news["sentiment_label"] == "Positive"].sort_values(
        "sentiment_score", ascending=False).head(2)

    if pct_change < 0 and not top_neg.empty:
        lines.append("Likely contributing headlines:")
        for _, row in top_neg.iterrows():
            lines.append(f"  - {row['headline']} ({row['date'].strftime('%Y-%m-%d')})")
    elif pct_change >= 0 and not top_pos.empty:
        lines.append("Likely contributing headlines:")
        for _, row in top_pos.iterrows():
            lines.append(f"  - {row['headline']} ({row['date'].strftime('%Y-%m-%d')})")

    return "\n".join(lines)


def _sector_summary(sector, news_df, days=1):
    tickers = [t for t, m in COMPANIES.items() if m["sector"] == sector]
    news = news_df[news_df["ticker"].isin(tickers)].sort_values("date")
    if news.empty:
        return f"No recent news found for the {sector} sector."

    latest_date = news["date"].max()
    todays = news[news["date"] == latest_date]
    pos = (todays["sentiment_label"] == "Positive").sum()
    neg = (todays["sentiment_label"] == "Negative").sum()
    neu = (todays["sentiment_label"] == "Neutral").sum()

    lines = [f"**{sector} sector — {latest_date.strftime('%Y-%m-%d')}**",
             f"{len(todays)} headlines: {pos} positive, {neg} negative, {neu} neutral."]
    for _, row in todays.head(5).iterrows():
        lines.append(f"  - [{row['sentiment_label']}] {row['headline']}")
    return "\n".join(lines)


def _general_summary(news_df, days=1):
    if news_df.empty:
        return "No news data is loaded yet. Generate or fetch data first."
    latest_date = news_df["date"].max()
    todays = news_df[news_df["date"] == latest_date]
    pos = (todays["sentiment_label"] == "Positive").sum()
    neg = (todays["sentiment_label"] == "Negative").sum()
    lines = [f"**Market news summary — {latest_date.strftime('%Y-%m-%d')}**",
             f"{len(todays)} headlines tracked: {pos} positive, {neg} negative."]
    for _, row in todays.head(6).iterrows():
        lines.append(f"  - [{row['sentiment_label']}] {row['headline']} ({row.get('ticker') or 'Market-wide'})")
    return "\n".join(lines)


def answer_question(question: str, news_df: pd.DataFrame, prices_df: pd.DataFrame) -> str:
    """Main entry point: rule-based retrieval, optionally polished by an LLM."""
    if news_df is None or news_df.empty:
        return "I don't have any news data loaded yet. Please generate or fetch data first."

    ticker = _find_ticker_in_question(question)
    sector = _find_sector_in_question(question)
    q_low = question.lower()

    if ticker:
        context = _company_recent_summary(ticker, news_df, prices_df)
    elif sector and any(w in q_low for w in SUMMARY_WORDS):
        context = _sector_summary(sector, news_df)
    elif any(w in q_low for w in SUMMARY_WORDS):
        context = _general_summary(news_df)
    else:
        context = _general_summary(news_df)

    llm_answer = _maybe_llm_polish(question, context)
    return llm_answer if llm_answer else context


def _maybe_llm_polish(question: str, context: str):
    """If an API key is configured, ask the LLM to turn the retrieved context
    into a more natural answer. Falls back silently to the raw context."""
    prompt = (
        "You are a financial news assistant. Using ONLY the data below, "
        f"answer the user's question concisely and factually.\n\n"
        f"Question: {question}\n\nData:\n{context}\n\nAnswer:"
    )
    try:
        if ANTHROPIC_API_KEY:
            import anthropic
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text
        elif OPENAI_API_KEY:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400,
            )
            return resp.choices[0].message.content
    except Exception:
        return None
    return None
