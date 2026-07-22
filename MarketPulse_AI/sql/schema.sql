-- MarketPulse AI database schema (SQLite)

CREATE TABLE IF NOT EXISTS companies (
    ticker      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    sector      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stock_prices (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker       TEXT NOT NULL REFERENCES companies(ticker),
    date         TEXT NOT NULL,
    open         REAL NOT NULL,
    high         REAL NOT NULL,
    low          REAL NOT NULL,
    close        REAL NOT NULL,
    volume       INTEGER NOT NULL,
    daily_return REAL,
    UNIQUE(ticker, date)
);

CREATE TABLE IF NOT EXISTS news (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker           TEXT REFERENCES companies(ticker),
    date             TEXT NOT NULL,
    headline         TEXT NOT NULL,
    source           TEXT,
    sentiment_score  REAL,
    sentiment_label  TEXT
);

CREATE INDEX IF NOT EXISTS idx_news_ticker_date ON news(ticker, date);
CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON stock_prices(ticker, date);
