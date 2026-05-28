"""
SQL analytics tools for SMRA.
All functions return pandas DataFrames.
"""

import os
import sqlite3
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "data/smra.db")


def _get_conn() -> sqlite3.Connection:
    """Return a SQLite connection to the stock price database."""
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"Database not found at '{DB_PATH}'. "
            "Run `python data/generate_db.py` first."
        )
    return sqlite3.connect(DB_PATH)


# ── Basic data retrieval ────────────────────────────────────────────────────

def get_ohlcv(symbol: str,
              start_date: Optional[str] = None,
              end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch OHLCV data for a symbol within an optional date range.

    Parameters
    ----------
    symbol     : Ticker symbol (e.g. 'AAPL')
    start_date : ISO date string 'YYYY-MM-DD' (inclusive)
    end_date   : ISO date string 'YYYY-MM-DD' (inclusive)

    Returns
    -------
    DataFrame with columns: date, open, high, low, close, volume, marketcap
    """
    query = "SELECT date, open, high, low, close, volume, marketcap FROM stock_prices WHERE symbol = ?"
    params: list = [symbol.upper()]

    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)

    query += " ORDER BY date ASC"

    with _get_conn() as conn:
        df = pd.read_sql_query(query, conn, params=params)

    df["date"] = pd.to_datetime(df["date"])
    return df


def get_available_symbols() -> pd.DataFrame:
    """Return all available symbols with company name and sector."""
    query = """
        SELECT DISTINCT symbol, company, sector
        FROM stock_prices
        ORDER BY sector, symbol
    """
    with _get_conn() as conn:
        return pd.read_sql_query(query, conn)


def execute_sql(query: str) -> pd.DataFrame:
    """
    Execute a raw SELECT SQL query safely (read-only).

    Raises ValueError for non-SELECT statements.
    """
    stripped = query.strip().upper()
    if not stripped.startswith("SELECT"):
        raise ValueError("Only SELECT queries are allowed.")
    with _get_conn() as conn:
        return pd.read_sql_query(query, conn)


# ── Technical indicators ────────────────────────────────────────────────────

def calculate_sma(symbol: str,
                  window: int = 20,
                  start_date: Optional[str] = None,
                  end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Calculate Simple Moving Average for a given window.

    Returns DataFrame with columns: date, close, sma_{window}
    """
    # Fetch extra rows so the first SMA value is valid
    df = get_ohlcv(symbol)  # full history for warm-up
    df = df.sort_values("date").reset_index(drop=True)
    df[f"sma_{window}"] = df["close"].rolling(window=window).mean().round(4)

    # Filter to requested range after computing indicator
    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df[["date", "close", f"sma_{window}"]].dropna().reset_index(drop=True)


def calculate_ema(symbol: str,
                  span: int = 20,
                  start_date: Optional[str] = None,
                  end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Calculate Exponential Moving Average with a given span.

    Returns DataFrame with columns: date, close, ema_{span}
    """
    df = get_ohlcv(symbol)
    df = df.sort_values("date").reset_index(drop=True)
    df[f"ema_{span}"] = df["close"].ewm(span=span, adjust=False).mean().round(4)

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df[["date", "close", f"ema_{span}"]].reset_index(drop=True)


def calculate_rsi(symbol: str, period: int = 14) -> pd.DataFrame:
    """
    Calculate RSI-{period} for a symbol.

    Returns DataFrame with columns: date, close, rsi
    """
    df = get_ohlcv(symbol)
    df = df.sort_values("date").reset_index(drop=True)

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).round(2)

    return df[["date", "close", "rsi"]].dropna().reset_index(drop=True)


def calculate_daily_returns(symbol: str,
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Calculate daily percentage price change.

    Returns DataFrame with columns: date, close, daily_return_pct
    """
    df = get_ohlcv(symbol)
    df = df.sort_values("date").reset_index(drop=True)
    df["daily_return_pct"] = df["close"].pct_change().mul(100).round(4)

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df[["date", "close", "daily_return_pct"]].dropna().reset_index(drop=True)


def calculate_rolling_volatility(symbol: str, window: int = 30) -> pd.DataFrame:
    """
    Calculate rolling annualised volatility (std of daily returns × √252).

    Returns DataFrame with columns: date, close, volatility_ann
    """
    df = get_ohlcv(symbol)
    df = df.sort_values("date").reset_index(drop=True)
    daily_ret = df["close"].pct_change()
    df["volatility_ann"] = (
        daily_ret.rolling(window=window).std() * np.sqrt(252) * 100
    ).round(4)

    return df[["date", "close", "volatility_ann"]].dropna().reset_index(drop=True)


# ── Aggregations ────────────────────────────────────────────────────────────

def get_sector_aggregation(sector: str,
                            start_date: Optional[str] = None,
                            end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Compute sector-level aggregations: avg close, total volume, avg marketcap.

    Returns DataFrame with columns: symbol, company, avg_close, total_volume, avg_marketcap
    """
    query = """
        SELECT symbol, company,
               ROUND(AVG(close), 2)      AS avg_close,
               SUM(volume)               AS total_volume,
               ROUND(AVG(marketcap), 2)  AS avg_marketcap
        FROM stock_prices
        WHERE sector = ?
    """
    params: list = [sector]

    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)

    query += " GROUP BY symbol, company ORDER BY avg_close DESC"

    with _get_conn() as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_best_worst_performers(start_date: Optional[str] = None,
                               end_date: Optional[str] = None,
                               top_n: int = 5) -> pd.DataFrame:
    """
    Identify best and worst performing symbols by cumulative % return.

    Returns DataFrame with columns: symbol, company, sector,
                                    start_close, end_close, return_pct, rank
    """
    query = """
        SELECT symbol, company, sector,
               FIRST_VALUE(close) OVER w AS start_close,
               LAST_VALUE(close)  OVER w AS end_close
        FROM stock_prices
        WHERE 1=1
    """
    params: list = []

    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)

    query += """
        WINDOW w AS (
            PARTITION BY symbol
            ORDER BY date
            ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
        )
    """

    with _get_conn() as conn:
        df = pd.read_sql_query(query, conn, params=params)

    df = df.drop_duplicates(subset="symbol")
    df["return_pct"] = ((df["end_close"] - df["start_close"]) / df["start_close"] * 100).round(2)
    df = df.sort_values("return_pct", ascending=False).reset_index(drop=True)

    best = df.head(top_n).copy()
    best["rank"] = "Top " + (best.index + 1).astype(str)

    worst = df.tail(top_n).copy().sort_values("return_pct")
    worst["rank"] = "Bottom " + (worst.index + 1).astype(str)

    return pd.concat([best, worst], ignore_index=True)


def get_latest_prices() -> pd.DataFrame:
    """Return the most recent closing price for every symbol."""
    query = """
        SELECT sp.symbol, sp.company, sp.sector, sp.date, sp.close, sp.volume, sp.marketcap
        FROM stock_prices sp
        INNER JOIN (
            SELECT symbol, MAX(date) AS max_date
            FROM stock_prices
            GROUP BY symbol
        ) latest ON sp.symbol = latest.symbol AND sp.date = latest.max_date
        ORDER BY sp.sector, sp.symbol
    """
    with _get_conn() as conn:
        return pd.read_sql_query(query, conn)
