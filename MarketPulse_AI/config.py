"""
MarketPulse AI - Central configuration.
Edit COMPANIES to track different tickers/sectors.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "market_pulse.db"

DATA_MODE = os.getenv("DATA_MODE", "sample")  # "sample" or "live"
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Universe of companies tracked by the app.
# alias list is used by the NLP company-extraction engine.
COMPANIES = {
    "AAPL": {"name": "Apple Inc.",       "sector": "Technology",   "aliases": ["apple", "aapl", "iphone"]},
    "MSFT": {"name": "Microsoft Corp.",  "sector": "Technology",   "aliases": ["microsoft", "msft", "azure"]},
    "GOOGL": {"name": "Alphabet Inc.",   "sector": "Technology",   "aliases": ["google", "alphabet", "googl"]},
    "AMZN": {"name": "Amazon.com Inc.",  "sector": "E-Commerce",   "aliases": ["amazon", "amzn"]},
    "META": {"name": "Meta Platforms",   "sector": "Technology",   "aliases": ["meta", "facebook", "instagram"]},
    "NVDA": {"name": "NVIDIA Corp.",     "sector": "Technology",   "aliases": ["nvidia", "nvda", "gpu"]},
    "TSLA": {"name": "Tesla Inc.",       "sector": "Automotive",   "aliases": ["tesla", "tsla", "elon musk", "ev"]},
    "JPM":  {"name": "JPMorgan Chase",   "sector": "Banking",      "aliases": ["jpmorgan", "jpm", "chase"]},
    "BAC":  {"name": "Bank of America",  "sector": "Banking",      "aliases": ["bank of america", "bac"]},
    "GS":   {"name": "Goldman Sachs",    "sector": "Banking",      "aliases": ["goldman sachs", "goldman", "gs"]},
}

TICKERS = list(COMPANIES.keys())
SECTORS = sorted(set(v["sector"] for v in COMPANIES.values()))

HISTORY_DAYS = 120  # how many days of sample history to simulate
