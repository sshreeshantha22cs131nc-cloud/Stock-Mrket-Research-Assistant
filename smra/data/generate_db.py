"""
Generate synthetic OHLCV stock price data for 30 symbols across 6 sectors
and store in SQLite database (data/smra.db).
"""

import sqlite3
import os
import random
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ── Sector / symbol configuration ──────────────────────────────────────────
UNIVERSE = {
    "Technology": {
        "AAPL": ("Apple Inc.", 185.0, 0.018),
        "MSFT": ("Microsoft Corporation", 375.0, 0.016),
        "GOOGL": ("Alphabet Inc.", 140.0, 0.019),
        "NVDA": ("NVIDIA Corporation", 495.0, 0.032),
        "META": ("Meta Platforms Inc.", 350.0, 0.022),
    },
    "Financials": {
        "JPM": ("JPMorgan Chase & Co.", 170.0, 0.014),
        "BAC": ("Bank of America Corp.", 33.0, 0.017),
        "GS": ("Goldman Sachs Group Inc.", 380.0, 0.015),
        "V": ("Visa Inc.", 270.0, 0.013),
        "MA": ("Mastercard Inc.", 450.0, 0.013),
    },
    "Healthcare": {
        "JNJ": ("Johnson & Johnson", 155.0, 0.011),
        "UNH": ("UnitedHealth Group Inc.", 520.0, 0.014),
        "PFE": ("Pfizer Inc.", 28.0, 0.016),
        "ABBV": ("AbbVie Inc.", 155.0, 0.015),
        "MRK": ("Merck & Co. Inc.", 125.0, 0.013),
    },
    "Energy": {
        "XOM": ("Exxon Mobil Corporation", 100.0, 0.017),
        "CVX": ("Chevron Corporation", 155.0, 0.016),
        "COP": ("ConocoPhillips", 115.0, 0.019),
        "SLB": ("SLB (Schlumberger)", 45.0, 0.021),
        "EOG": ("EOG Resources Inc.", 120.0, 0.020),
    },
    "Consumer Discretionary": {
        "AMZN": ("Amazon.com Inc.", 185.0, 0.020),
        "TSLA": ("Tesla Inc.", 250.0, 0.035),
        "HD": ("The Home Depot Inc.", 350.0, 0.014),
        "MCD": ("McDonald's Corporation", 295.0, 0.012),
        "NKE": ("Nike Inc.", 100.0, 0.016),
    },
    "Consumer Staples": {
        "PG": ("Procter & Gamble Co.", 155.0, 0.010),
        "KO": ("The Coca-Cola Company", 60.0, 0.010),
        "WMT": ("Walmart Inc.", 165.0, 0.012),
        "COST": ("Costco Wholesale Corp.", 700.0, 0.013),
        "CL": ("Colgate-Palmolive Co.", 90.0, 0.011),
    },
}

# Approximate market caps in USD billions
MARKET_CAPS = {
    "AAPL": 2900, "MSFT": 2800, "GOOGL": 1750, "NVDA": 1200, "META": 900,
    "JPM": 490, "BAC": 260, "GS": 130, "V": 550, "MA": 420,
    "JNJ": 370, "UNH": 480, "PFE": 160, "ABBV": 270, "MRK": 320,
    "XOM": 400, "CVX": 290, "COP": 130, "SLB": 65, "EOG": 70,
    "AMZN": 1900, "TSLA": 800, "HD": 380, "MCD": 210, "NKE": 150,
    "PG": 370, "KO": 260, "WMT": 440, "COST": 310, "CL": 50,
}


def generate_trading_dates(year: int = 2025):
    """Return list of trading dates (Mon-Fri) for the given year."""
    start = date(year, 1, 2)
    end = date(year, 12, 31)
    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # Mon=0 … Fri=4
            dates.append(current.isoformat())
        current += timedelta(days=1)
    return dates


def generate_ohlcv(symbol: str, company: str, sector: str,
                   start_price: float, daily_vol: float,
                   trading_dates: list, base_mcap: float):
    """Simulate realistic OHLCV data using a geometric random walk."""
    rng = np.random.default_rng(seed=abs(hash(symbol)) % (2**31))
    n = len(trading_dates)

    # Drift: slight upward bias (~8 % annual)
    mu = 0.08 / 252

    # Generate log-returns
    log_returns = rng.normal(mu, daily_vol, n)

    # Build close prices
    closes = np.zeros(n)
    closes[0] = start_price
    for i in range(1, n):
        closes[i] = closes[i - 1] * math.exp(log_returns[i])

    rows = []
    for i, dt in enumerate(trading_dates):
        close = round(closes[i], 2)
        # Intraday range proportional to volatility
        intraday_range = close * daily_vol * rng.uniform(0.8, 2.0)
        high = round(close + intraday_range * rng.uniform(0.3, 0.7), 2)
        low = round(close - intraday_range * rng.uniform(0.3, 0.7), 2)
        open_price = round(low + (high - low) * rng.uniform(0.2, 0.8), 2)

        # Volume: base volume with random variation
        base_vol = int(base_mcap * 1e9 / close / 252)  # rough daily turnover
        volume = int(base_vol * rng.uniform(0.5, 2.0))

        # Market cap at close
        shares = base_mcap * 1e9 / start_price
        mcap = round(close * shares / 1e9, 2)

        rows.append((symbol, company, sector, dt,
                     open_price, high, low, close, volume, mcap))
    return rows


def create_database(db_path: str = "data/smra.db"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS stock_prices")
    cur.execute("""
        CREATE TABLE stock_prices (
            symbol    TEXT NOT NULL,
            company   TEXT NOT NULL,
            sector    TEXT NOT NULL,
            date      TEXT NOT NULL,
            open      REAL NOT NULL,
            high      REAL NOT NULL,
            low       REAL NOT NULL,
            close     REAL NOT NULL,
            volume    INTEGER NOT NULL,
            marketcap REAL,
            PRIMARY KEY (symbol, date)
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_date   ON stock_prices(date)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_sector ON stock_prices(sector)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_sym_date ON stock_prices(symbol, date DESC)")

    trading_dates = generate_trading_dates(2025)
    all_rows = []

    for sector, symbols in UNIVERSE.items():
        for symbol, (company, start_price, daily_vol) in symbols.items():
            base_mcap = MARKET_CAPS.get(symbol, 100)
            rows = generate_ohlcv(symbol, company, sector,
                                  start_price, daily_vol,
                                  trading_dates, base_mcap)
            all_rows.extend(rows)

    cur.executemany(
        "INSERT OR REPLACE INTO stock_prices VALUES (?,?,?,?,?,?,?,?,?,?)",
        all_rows
    )
    conn.commit()
    conn.close()

    print(f"✅  Database created: {db_path}")
    print(f"   Rows inserted : {len(all_rows)}")
    print(f"   Trading days  : {len(trading_dates)}")
    print(f"   Symbols       : 30")


if __name__ == "__main__":
    create_database()
