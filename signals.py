"""Swing-trading indicators, signals, trade plans and backtest (daily candles)."""
import numpy as np
import pandas as pd

COLORS = {"BUY": "#1a7f37", "WATCH": "#9a6700", "SELL / AVOID": "#cf222e", "NEUTRAL": "#6e7781"}


# ---------------------------------------------------------------- data + indicators
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l = df["Close"], df["High"], df["Low"]
    df["SMA20"] = c.rolling(20).mean()
    df["SMA50"] = c.rolling(50).mean()
    df["SMA200"] = c.rolling(200).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(100)

    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACDsig"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACDhist"] = df["MACD"] - df["MACDsig"]

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["VolRatio"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["High52"] = h.rolling(252, min_periods=200).max()
    return df


def score_row(df: pd.DataFrame, i: int) -> tuple[int, list[str]]:
    """Bullish score 0-7 with human-readable reasons, evaluated at positional index i."""
    r, prev = df.iloc[i], df.iloc[i - 1]
    hist = df["MACDhist"].iloc[i - 5:i + 1]
    pts, why = 0, []
    if r.Close > r.SMA200:
        pts += 1; why.append("Above 200-DMA (long-term uptrend)")
    if r.SMA50 > r.SMA200:
        pts += 1; why.append("50-DMA > 200-DMA (golden-cross regime)")
    if r.Close > r.SMA20 > r.SMA50:
        pts += 1; why.append("Price > 20-DMA > 50-DMA (short-term trend up)")
    if r.MACD > r.MACDsig:
        pts += 1; why.append("MACD above signal line")
    if r.MACDhist > 0 and (hist < 0).any():
        pts += 1; why.append("Fresh MACD bullish crossover (last 5 days)")
    if 45 <= r.RSI <= 68:
        pts += 1; why.append(f"RSI {r.RSI:.0f}: healthy momentum, not overbought")
    if r.VolRatio >= 1.3 and r.Close > prev.Close:
        pts += 1; why.append(f"Up-day on {r.VolRatio:.1f}× average volume")
    return pts, why


def signal(df: pd.DataFrame, i: int) -> str:
    r = df.iloc[i]
    pts, _ = score_row(df, i)
    if r.RSI >= 75 or (r.Close < r.SMA50 and r.MACD < r.MACDsig):
        return "SELL / AVOID"
    if pts >= 5 and r.RSI < 70:
        return "BUY"
    if pts >= 3:
        return "WATCH"
    return "NEUTRAL"


def trade_plan(df: pd.DataFrame, atr_stop: float, rr: float) -> dict:
    r = df.iloc[-1]
    entry = r.Close
    stop = entry - atr_stop * r.ATR
    target = entry + rr * (entry - stop)
    trail = max(r.SMA20, entry - atr_stop * r.ATR)
    return dict(entry=entry, stop=stop, target=target, trail=trail,
                risk_pct=(entry - stop) / entry * 100, reward_pct=(target - entry) / entry * 100)


def backtest(df: pd.DataFrame, atr_stop: float, rr: float) -> tuple[pd.DataFrame, list]:
    """Enter next open on BUY; exit at stop, target, or SELL signal. One position at a time."""
    trades, markers, pos = [], [], None
    for i in range(200, len(df) - 1):
        row, nxt = df.iloc[i], df.iloc[i + 1]
        if pos is None:
            if signal(df, i) == "BUY":
                entry = nxt.Open
                stop = entry - atr_stop * row.ATR
                pos = dict(date=df.index[i + 1], entry=entry, stop=stop,
                           target=entry + rr * (entry - stop))
                markers.append(("buy", df.index[i + 1], entry))
            continue
        exit_px = reason = None
        if nxt.Low <= pos["stop"]:
            exit_px, reason = pos["stop"], "Stop-loss"
        elif nxt.High >= pos["target"]:
            exit_px, reason = pos["target"], "Target"
        elif signal(df, i) == "SELL / AVOID":
            exit_px, reason = nxt.Open, "Sell signal"
        if exit_px is not None:
            trades.append(dict(Entry=pos["date"].date(), Exit=df.index[i + 1].date(),
                               Buy=round(pos["entry"], 2), Sell=round(exit_px, 2),
                               Return_pct=round((exit_px / pos["entry"] - 1) * 100, 2), Reason=reason))
            markers.append(("sell", df.index[i + 1], exit_px))
            pos = None
    return pd.DataFrame(trades), markers


def color_signal(v):
    return f"color: white; background-color: {COLORS.get(v, '#6e7781')}; font-weight: 600"
