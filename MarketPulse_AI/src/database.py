"""
MarketPulse AI - SQLite data access layer.
"""
import sqlite3
from pathlib import Path
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DB_PATH, COMPANIES, BASE_DIR


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn


def init_db():
    """Create tables from schema.sql and seed the companies table."""
    schema_path = BASE_DIR / "sql" / "schema.sql"
    conn = get_connection()
    with open(schema_path, "r") as f:
        conn.executescript(f.read())

    cur = conn.cursor()
    for ticker, meta in COMPANIES.items():
        cur.execute(
            "INSERT OR IGNORE INTO companies (ticker, name, sector) VALUES (?, ?, ?)",
            (ticker, meta["name"], meta["sector"]),
        )
    conn.commit()
    conn.close()


def bulk_insert_prices(df: pd.DataFrame):
    conn = get_connection()
    df.to_sql("stock_prices", conn, if_exists="append", index=False,
              method="multi", chunksize=500)
    conn.close()


def bulk_insert_news(df: pd.DataFrame):
    conn = get_connection()
    df.to_sql("news", conn, if_exists="append", index=False,
              method="multi", chunksize=500)
    conn.close()


def clear_all_data():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM stock_prices")
    cur.execute("DELETE FROM news")
    conn.commit()
    conn.close()


def load_prices(ticker: str = None) -> pd.DataFrame:
    conn = get_connection()
    if ticker:
        q = "SELECT * FROM stock_prices WHERE ticker = ? ORDER BY date"
        df = pd.read_sql_query(q, conn, params=(ticker,))
    else:
        df = pd.read_sql_query("SELECT * FROM stock_prices ORDER BY ticker, date", conn)
    conn.close()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_news(ticker: str = None) -> pd.DataFrame:
    conn = get_connection()
    if ticker:
        q = "SELECT * FROM news WHERE ticker = ? ORDER BY date"
        df = pd.read_sql_query(q, conn, params=(ticker,))
    else:
        df = pd.read_sql_query("SELECT * FROM news ORDER BY date", conn)
    conn.close()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_companies() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM companies", conn)
    conn.close()
    return df


def row_count():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM stock_prices")
    n_prices = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM news")
    n_news = cur.fetchone()[0]
    conn.close()
    return n_prices, n_news
