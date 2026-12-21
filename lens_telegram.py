"""
AI Lens -> Telegram signal bot (free, runs on your own PC)

Rebuilds the LONG / SHORT setup logic of the open-source "AI Agent Lens"
TradingView indicator (MIT, github.com/roan-maverick/tradingview-indicator-for-ai-agents)
in Python, checks gold, S&P 500 and Nasdaq on the 15m chart after every candle closes, and sends you
a Telegram message every 15 min: Wait / Buy / Sell for each market.

Setup:
  1. pip install yfinance pandas requests
  2. Put your bot token and chat id below (see the guide in the chat).
  3. python lens_telegram.py --test     (sends a test message)
     python lens_telegram.py            (runs forever, checks every 15 min)

Not financial advice. Signals are only as good as the indicator's rules.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ── YOUR SETTINGS ─────────────────────────────────────────────────────────────
TELEGRAM_TOKEN = os.getenv("TG_TOKEN", "PASTE_YOUR_BOT_TOKEN_HERE")
TELEGRAM_CHAT_ID = os.getenv("TG_CHAT_ID", "7844017580")

# Markets to watch: Yahoo symbol -> name in the message (free futures data)
MARKETS = {
    "GC=F": "Gold",       # gold futures (tracks XAUUSD)
    "ES=F": "S&P 500",    # E-mini S&P 500 futures
    "NQ=F": "Nasdaq",     # E-mini Nasdaq 100 futures
}
INTERVAL = "15m"

# Indicator inputs (same defaults as AI Agent Lens)
SCORE_THRESHOLD = 70
BLOCK_HIGH_VOL = True
HTF_RULE = "4h"          # higher timeframe ("240" in Pine)
HTF_EMA_LEN = 50
EMA_FAST, EMA_MID, EMA_SLOW = 20, 50, 200
SLOPE_LEN = 5
RSI_LEN, RSI_OB, RSI_OS = 14, 75, 25
ADX_LEN, ADX_TREND = 14, 20
VOL_LEN = 20
ATR_LEN, ATR_PCT_LEN, HIGH_VOL_PCT = 14, 100, 90
STOP_ATR, T1_R, T2_R = 1.5, 1.5, 3.0

STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lens_state.json")


# ── PINE-STYLE HELPERS ────────────────────────────────────────────────────────
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def true_range(df):
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)


def dmi(df, n):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = rma(true_range(df), n)
    plus = 100 * rma(pd.Series(plus_dm, index=df.index), n) / tr
    minus = 100 * rma(pd.Series(minus_dm, index=df.index), n) / tr
    dx = (plus - minus).abs() / (plus + minus).replace(0, np.nan)
    adx = 100 * rma(dx.fillna(0), n)
    return plus, minus, adx


def percentrank(s, n):
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan)
    for i in range(n, len(vals)):
        window = vals[i - n:i]
        out[i] = np.sum(window <= vals[i]) / n * 100
    return pd.Series(out, index=s.index)


# ── INDICATOR ─────────────────────────────────────────────────────────────────
def compute(df):
    """df: closed 15m candles with Open/High/Low/Close/Volume, UTC index."""
    c, o = df["Close"], df["Open"]
    emaF, emaM, emaS = ema(c, EMA_FAST), ema(c, EMA_MID), ema(c, EMA_SLOW)
    rsiV = rsi(c, RSI_LEN)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    diP, diM, adx = dmi(df, ADX_LEN)
    atr = rma(true_range(df), ATR_LEN)
    atrPct = percentrank(atr, ATR_PCT_LEN)
    volAvg = df["Volume"].rolling(VOL_LEN).mean()
    relVol = (df["Volume"] / volAvg.replace(0, np.nan)).fillna(0)

    # Higher-timeframe bias: last *completed* 4h candle close vs its EMA50
    htf = df.resample(HTF_RULE, label="left", closed="left").agg({"Close": "last"}).dropna()
    htf["ema"] = ema(htf["Close"], HTF_EMA_LEN)
    htf["bias"] = np.sign(htf["Close"] - htf["ema"]).shift(1)  # previous 4h bar
    bucket = df.index.floor(HTF_RULE)
    htfBias = pd.Series(htf["bias"].reindex(bucket).to_numpy(), index=df.index).fillna(0)

    slopeUp = emaS > emaS.shift(SLOPE_LEN)
    slopeDn = emaS < emaS.shift(SLOPE_LEN)
    trendUp = (c > emaS) & slopeUp & (adx >= ADX_TREND)
    trendDn = (c < emaS) & slopeDn & (adx >= ADX_TREND)
    highVol = atrPct >= HIGH_VOL_PCT
    regime = np.where(highVol, "HIGH_VOLATILITY", np.where(trendUp, "TREND_UP", np.where(trendDn, "TREND_DOWN", "RANGE")))

    bull, bear = c > o, c < o
    lTrend = (emaF > emaM) * 7 + (emaM > emaS) * 7 + (c > emaF) * 6
    sTrend = (emaF < emaM) * 7 + (emaM < emaS) * 7 + (c < emaF) * 6
    lMom = np.where(rsiV > 50, np.where(rsiV >= RSI_OB, 4, 10), 0) + (hist > 0) * 5 + (hist > hist.shift(1)) * 5
    sMom = np.where(rsiV < 50, np.where(rsiV <= RSI_OS, 4, 10), 0) + (hist < 0) * 5 + (hist < hist.shift(1)) * 5
    lStr = (diP > diM) * 10 + ((diP > diM) & (adx >= ADX_TREND)) * 10
    sStr = (diM > diP) * 10 + ((diM > diP) & (adx >= ADX_TREND)) * 10
    lVol = np.where(bull & (relVol >= 1.5), 20, np.where(bull & (relVol >= 1.0), 12, np.where(bull, 6, 0)))
    sVol = np.where(bear & (relVol >= 1.5), 20, np.where(bear & (relVol >= 1.0), 12, np.where(bear, 6, 0)))
    lHtf = np.where(htfBias == 1, 20, np.where(htfBias == 0, 10, 0))
    sHtf = np.where(htfBias == -1, 20, np.where(htfBias == 0, 10, 0))

    out = pd.DataFrame(index=df.index)
    out["close"] = c
    out["high"], out["low"] = df["High"], df["Low"]
    out["atr"] = atr
    out["regime"] = regime
    out["long"] = (lTrend + lMom + lStr + lVol + lHtf).astype(int)
    out["short"] = (sTrend + sMom + sStr + sVol + sHtf).astype(int)
    # "x of 5 aligned" = factors scoring 12+ of 20, for each side
    out["l_aligned"] = sum((pd.Series(np.asarray(f), index=df.index) >= 12).astype(int) for f in (lTrend, lMom, lStr, lVol, lHtf))
    out["s_aligned"] = sum((pd.Series(np.asarray(f), index=df.index) >= 12).astype(int) for f in (sTrend, sMom, sStr, sVol, sHtf))

    blocked = BLOCK_HIGH_VOL & (out["regime"] == "HIGH_VOLATILITY")
    longCond = (out["long"] >= SCORE_THRESHOLD) & (out["long"].shift(1) < SCORE_THRESHOLD) & (out["regime"] != "TREND_DOWN") & ~blocked
    shortCond = (out["short"] >= SCORE_THRESHOLD) & (out["short"].shift(1) < SCORE_THRESHOLD) & (out["regime"] != "TREND_UP") & ~blocked
    out["longSig"] = longCond & ~shortCond
    out["shortSig"] = shortCond & ~longCond

    # Trade tracking, same as the indicator (stop checked first; a same-side setup is ignored)
    side, status, entry, stop, t1, t2 = 0, "NONE", np.nan, np.nan, np.nan, np.nan
    opened, sides, statuses, entries, stops, t1s, t2s = [], [], [], [], [], [], []
    for r in out.itertuples():
        ev = ""
        if side == 1:
            if r.low <= stop:
                status, side = ("STOPPED_AFTER_T1" if status == "TARGET_1_HIT" else "STOPPED"), 0
            elif r.high >= t2:
                status, side = "TARGET_2_HIT", 0
            elif r.high >= t1 and status == "ACTIVE":
                status = "TARGET_1_HIT"
        elif side == -1:
            if r.high >= stop:
                status, side = ("STOPPED_AFTER_T1" if status == "TARGET_1_HIT" else "STOPPED"), 0
            elif r.low <= t2:
                status, side = "TARGET_2_HIT", 0
            elif r.low <= t1 and status == "ACTIVE":
                status = "TARGET_1_HIT"
        if (r.longSig and side != 1) or (r.shortSig and side != -1):
            side = 1 if r.longSig else -1
            risk = STOP_ATR * r.atr
            entry, stop = r.close, r.close - side * risk
            t1, t2 = r.close + side * T1_R * risk, r.close + side * T2_R * risk
            status, ev = "ACTIVE", ("LONG" if side == 1 else "SHORT")
        opened.append(ev); sides.append(side); statuses.append(status)
        entries.append(entry); stops.append(stop); t1s.append(t1); t2s.append(t2)
    out["opened"], out["side"], out["status"] = opened, sides, statuses
    out["entry"], out["stop"], out["t1"], out["t2"] = entries, stops, t1s, t2s
    return out


# ── DATA + TELEGRAM ───────────────────────────────────────────────────────────
def get_closed_candles(symbol):
    df = yf.download(symbol, period="30d", interval=INTERVAL, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(minutes=15) <= now]  # drop the candle still forming


def send(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": text}, timeout=20)
    if not r.ok:
        print("Telegram error:", r.text)


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(s):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f)


def title(x):
    return x.replace("_", " ").capitalize()


def panel_status(last):
    """WAIT / BUY / SELL and the panel's second line, same logic as the AI Lens panel."""
    long_leads = last.side == 1 or (last.side == 0 and last.long >= last.short)
    lead = last.long if long_leads else last.short
    if last.side == 1:
        word, icon = "Buy", "🟢"
    elif last.side == -1:
        word, icon = "Sell", "🔴"
    else:
        word, icon = "Wait", "⚪"
    if last.side != 0:
        sub = "setup active" if last.status == "ACTIVE" else title(last.status).lower()
    elif lead >= SCORE_THRESHOLD - 15:
        sub = f"{'long' if long_leads else 'short'} building {lead}/{SCORE_THRESHOLD}"
    else:
        sub = "no confluence"
    return word, icon, sub


def check_once():
    """Every 15 min: one message with Wait / Buy / Sell for every market."""
    now = pd.Timestamp.now(tz="UTC")
    summary, details, newest = [], [], None
    for symbol, name in MARKETS.items():
        try:
            res = compute(get_closed_candles(symbol))
        except Exception as e:
            print(f"{name}: data error {e}")
            summary.append(f"❔ {name} no data")
            continue
        last = res.iloc[-1]
        bar_end = res.index[-1] + pd.Timedelta(minutes=15)
        print(f"[{datetime.now():%H:%M:%S}] {name} bar {res.index[-1]:%H:%M}  close {last.close:.2f}  L{last.long} S{last.short}  {last.regime}")
        if now - bar_end > pd.Timedelta(minutes=20):
            summary.append(f"💤 {name} closed")
            continue
        newest = bar_end if newest is None or bar_end > newest else newest
        word, icon, sub = panel_status(last)
        summary.append(f"{icon} {word} {name}")
        if last.longSig or last.shortSig:
            # Fresh signal on this candle: show it as a new trade from this candle's close
            sgn = 1 if last.longSig else -1
            risk = STOP_ATR * last.atr
            word, icon = ("Buy", "🟢") if sgn == 1 else ("Sell", "🔴")
            summary[-1] = f"{icon} {word} {name}"
            line = (f"🚨 NEW {word.upper()} — {name} · L{last.long}/S{last.short} · {last.close:.2f}\n"
                    f"   Stop {last.close - sgn * risk:.2f} · T1 {last.close + sgn * T1_R * risk:.2f} · "
                    f"T2 {last.close + sgn * T2_R * risk:.2f}")
        else:
            line = f"{name}: {sub} · L{last.long}/S{last.short} · {last.close:.2f}"
            if last.side != 0:
                line += f"\n   Entry {last.entry:.2f} · Stop {last.stop:.2f} · T1 {last.t1:.2f} · T2 {last.t2:.2f}"
        details.append(line)

    if newest is None:
        print("All markets closed, nothing sent.")
        return
    key = newest.strftime("%Y-%m-%d %H:%M")
    state = load_state()
    if state.get("last_bar") == key:
        return  # already reported this candle
    send(", ".join(summary) + "\n" + "\n".join(details))
    state["last_bar"] = key
    save_state(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="send a test Telegram message and exit")
    ap.add_argument("--once", action="store_true", help="check one time and exit")
    a = ap.parse_args()

    if "PASTE_" in TELEGRAM_TOKEN or "PASTE_" in TELEGRAM_CHAT_ID:
        sys.exit("Put your Telegram bot token and chat id at the top of the file first.")
    if a.test:
        send("✅ AI Lens bot is connected.")
        print("Test message sent.")
        return
    if a.once:
        check_once()
        return

    print("Running. Checks 1 minute after every 15m candle closes. Ctrl+C to stop.")
    while True:
        now = time.time()
        next_run = (now // 900 + 1) * 900 + 60  # 1 min after each :00 :15 :30 :45
        time.sleep(max(1, next_run - now))
        try:
            check_once()
        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    main()
