"""
MarketPulse AI - NLP Engine
Handles:
  1) Financial sentiment analysis (VADER, pure-python -> works fully offline)
  2) Company / ticker extraction from free text via alias matching
"""
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import COMPANIES

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _analyzer = SentimentIntensityAnalyzer()
    _VADER_AVAILABLE = True
except Exception:
    _analyzer = None
    _VADER_AVAILABLE = False

# Small offline fallback lexicon (used only if vaderSentiment isn't installed)
_POS_WORDS = {
    "beat", "beats", "surge", "surges", "soar", "soars", "rally", "gain", "gains",
    "record", "growth", "profit", "profits", "upgrade", "upgraded", "strong",
    "outperform", "bullish", "positive", "rises", "rise", "jump", "jumps",
    "boost", "boosts", "expansion", "success", "successful", "win", "wins",
}
_NEG_WORDS = {
    "miss", "misses", "plunge", "plunges", "slump", "falls", "fall", "drop",
    "drops", "loss", "losses", "downgrade", "downgraded", "weak", "underperform",
    "bearish", "negative", "decline", "declines", "cuts", "cut", "layoffs",
    "lawsuit", "recall", "crash", "crashes", "sell-off", "selloff", "warning",
    "probe", "investigation", "fraud", "scandal",
}

# Financial-domain sentiment boost words (VADER's general lexicon under-weights these)
_FIN_LEXICON_UPDATE = {
    "beat": 2.5, "beats": 2.5, "surge": 3.0, "surges": 3.0, "soar": 3.0, "soars": 3.0,
    "rally": 2.2, "record high": 3.0, "upgrade": 2.3, "upgraded": 2.3, "bullish": 2.5,
    "outperform": 2.3, "plunge": -3.0, "plunges": -3.0, "slump": -2.5, "downgrade": -2.3,
    "downgraded": -2.3, "bearish": -2.5, "underperform": -2.3, "recall": -2.0,
    "lawsuit": -2.2, "probe": -2.0, "investigation": -2.0, "fraud": -3.0,
    "scandal": -2.8, "layoffs": -2.5, "sell-off": -2.5, "selloff": -2.5,
}

if _VADER_AVAILABLE:
    _analyzer.lexicon.update(_FIN_LEXICON_UPDATE)


def analyze_sentiment(text: str):
    """Return (score in [-1,1], label in {Positive, Negative, Neutral})."""
    if not text or not text.strip():
        return 0.0, "Neutral"

    if _VADER_AVAILABLE:
        score = _analyzer.polarity_scores(text)["compound"]
    else:
        words = re.findall(r"[a-zA-Z\-]+", text.lower())
        pos = sum(1 for w in words if w in _POS_WORDS)
        neg = sum(1 for w in words if w in _NEG_WORDS)
        total = pos + neg
        score = 0.0 if total == 0 else (pos - neg) / total

    if score >= 0.15:
        label = "Positive"
    elif score <= -0.15:
        label = "Negative"
    else:
        label = "Neutral"
    return round(float(score), 4), label


def extract_companies(text: str):
    """Return list of tickers mentioned in text, matched via alias dictionary."""
    if not text:
        return []
    text_low = text.lower()
    found = []
    for ticker, meta in COMPANIES.items():
        for alias in meta["aliases"]:
            if re.search(r"\b" + re.escape(alias) + r"\b", text_low):
                found.append(ticker)
                break
    return found


def batch_analyze(headlines):
    """headlines: list[str] -> list[dict(headline, ticker, sentiment_score, sentiment_label)]"""
    results = []
    for h in headlines:
        score, label = analyze_sentiment(h)
        tickers = extract_companies(h) or [None]
        for t in tickers:
            results.append({
                "headline": h,
                "ticker": t,
                "sentiment_score": score,
                "sentiment_label": label,
            })
    return results


def engine_info():
    return "VADER (financial-tuned)" if _VADER_AVAILABLE else "Offline lexicon fallback"
