"""
Plotly chart generation utilities for SMRA.
"""

from typing import Optional
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Colour palette ──────────────────────────────────────────────────────────
COLOURS = {
    "sma_5":   "#f59e0b",
    "sma_10":  "#10b981",
    "sma_20":  "#3b82f6",
    "sma_50":  "#8b5cf6",
    "sma_200": "#ef4444",
    "ema":     "#f97316",
    "rsi":     "#6366f1",
    "vol":     "#64748b",
}

SECTOR_COLOURS = [
    "#3b82f6", "#10b981", "#f59e0b", "#ef4444",
    "#8b5cf6", "#f97316", "#06b6d4", "#84cc16",
]


def plot_price_with_sma(symbol: str,
                        df_ohlcv: pd.DataFrame,
                        sma_dict: Optional[dict] = None) -> go.Figure:
    """
    Candlestick chart with optional SMA overlays.

    Parameters
    ----------
    symbol   : Ticker symbol for the title
    df_ohlcv : DataFrame with columns date, open, high, low, close, volume
    sma_dict : {window_label: Series/array} e.g. {"sma_20": pd.Series(...)}
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df_ohlcv["date"],
            open=df_ohlcv["open"],
            high=df_ohlcv["high"],
            low=df_ohlcv["low"],
            close=df_ohlcv["close"],
            name=symbol,
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )

    # SMA overlays
    if sma_dict:
        for label, series in sma_dict.items():
            colour = COLOURS.get(label, "#94a3b8")
            fig.add_trace(
                go.Scatter(
                    x=df_ohlcv["date"],
                    y=series,
                    mode="lines",
                    name=label.upper(),
                    line=dict(color=colour, width=1.5),
                ),
                row=1, col=1,
            )

    # Volume bars
    colours = [
        "#10b981" if c >= o else "#ef4444"
        for c, o in zip(df_ohlcv["close"], df_ohlcv["open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df_ohlcv["date"],
            y=df_ohlcv["volume"],
            name="Volume",
            marker_color=colours,
            opacity=0.6,
        ),
        row=2, col=1,
    )

    fig.update_layout(
        title=f"{symbol} — Price & Moving Averages",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=20),
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def plot_returns_bar(df_returns: pd.DataFrame,
                     title: str = "Stock Returns (%)") -> go.Figure:
    """
    Horizontal bar chart of returns.

    df_returns must have columns: symbol, return_pct
    """
    df = df_returns.sort_values("return_pct", ascending=True)
    colours = ["#10b981" if v >= 0 else "#ef4444" for v in df["return_pct"]]

    fig = go.Figure(
        go.Bar(
            x=df["return_pct"],
            y=df["symbol"],
            orientation="h",
            marker_color=colours,
            text=df["return_pct"].apply(lambda v: f"{v:+.2f}%"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Return (%)",
        template="plotly_dark",
        height=max(300, len(df) * 35 + 80),
        margin=dict(l=60, r=60, t=60, b=40),
    )
    return fig


def plot_sector_heatmap(df_sector: pd.DataFrame) -> go.Figure:
    """
    Heatmap of average close prices by sector.

    df_sector must have columns: symbol, sector, avg_close (or return_pct)
    """
    pivot_col = "return_pct" if "return_pct" in df_sector.columns else "avg_close"

    fig = go.Figure(
        go.Bar(
            x=df_sector["symbol"],
            y=df_sector[pivot_col],
            marker=dict(
                color=df_sector[pivot_col],
                colorscale="RdYlGn",
                showscale=True,
            ),
            text=df_sector[pivot_col].apply(
                lambda v: f"{v:+.2f}%" if pivot_col == "return_pct" else f"${v:.2f}"
            ),
            textposition="outside",
        )
    )
    label = "Return (%)" if pivot_col == "return_pct" else "Avg Close (USD)"
    fig.update_layout(
        title="Sector Performance Overview",
        yaxis_title=label,
        template="plotly_dark",
        height=420,
        margin=dict(l=40, r=20, t=60, b=60),
    )
    return fig


def plot_rsi(symbol: str, df_rsi: pd.DataFrame) -> go.Figure:
    """
    RSI chart with overbought (70) and oversold (30) reference lines.

    df_rsi must have columns: date, rsi
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df_rsi["date"],
            y=df_rsi["rsi"],
            mode="lines",
            name="RSI-14",
            line=dict(color=COLOURS["rsi"], width=2),
        )
    )

    # Overbought / oversold bands
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,68,68,0.1)",
                  line_width=0, annotation_text="Overbought", annotation_position="top left")
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(16,185,129,0.1)",
                  line_width=0, annotation_text="Oversold", annotation_position="bottom left")
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", line_width=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#10b981", line_width=1)

    fig.update_layout(
        title=f"{symbol} — RSI (14)",
        yaxis=dict(range=[0, 100], title="RSI"),
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_volatility(symbol: str, df_vol: pd.DataFrame) -> go.Figure:
    """
    Rolling annualised volatility chart.

    df_vol must have columns: date, volatility_ann
    """
    fig = go.Figure(
        go.Scatter(
            x=df_vol["date"],
            y=df_vol["volatility_ann"],
            mode="lines",
            fill="tozeroy",
            name="30d Volatility",
            line=dict(color=COLOURS["vol"], width=2),
            fillcolor="rgba(100,116,139,0.2)",
        )
    )
    fig.update_layout(
        title=f"{symbol} — 30-Day Rolling Volatility (Annualised %)",
        yaxis_title="Volatility (%)",
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig
