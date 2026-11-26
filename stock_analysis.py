"""Market data and analysis used by the Telegram bot.

The analysis functions mirror I-Cheng-stock-analyzer's Streamlit source
(streamlit_app.py, Git blob 6723636b2028d1a8993b2067ea2e04007dab5130).
Caching and presentation are handled by each application.
"""

import datetime
from datetime import timedelta, timezone
import json
import math
import os
import re

import pandas as pd
import twstock
import yfinance as yf

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def get_secret(name: str, default=None):
    return os.getenv(name, default)


TW_TZ = timezone(timedelta(hours=8))


FIRST_STAGE_KEEP = 50


BATCH_SIZE = 80


MIN_AVG_TURNOVER = 8_000_000


STRONG_BULL_SCORE = 2.0


PULLBACK_MIN_SCORE = 0.0


US_QUICK_POOL = [
    ("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "NVIDIA"),
    ("AMZN", "Amazon"), ("META", "Meta"), ("GOOGL", "Alphabet"),
    ("TSLA", "Tesla"), ("AVGO", "Broadcom"), ("AMD", "AMD"),
    ("NFLX", "Netflix"), ("CRM", "Salesforce"), ("ORCL", "Oracle"),
    ("ADBE", "Adobe"), ("QCOM", "Qualcomm"), ("INTC", "Intel"),
    ("MU", "Micron"), ("AMAT", "Applied Materials"), ("LRCX", "Lam Research"),
    ("KLAC", "KLA"), ("PANW", "Palo Alto Networks"), ("CRWD", "CrowdStrike"),
    ("PLTR", "Palantir"), ("UBER", "Uber"), ("SHOP", "Shopify"),
    ("COIN", "Coinbase"), ("JPM", "JPMorgan"), ("BAC", "Bank of America"),
    ("GS", "Goldman Sachs"), ("V", "Visa"), ("MA", "Mastercard"),
    ("WMT", "Walmart"), ("COST", "Costco"), ("HD", "Home Depot"),
    ("LLY", "Eli Lilly"), ("UNH", "UnitedHealth"), ("JNJ", "Johnson & Johnson"),
    ("XOM", "Exxon Mobil"), ("CVX", "Chevron"), ("CAT", "Caterpillar"),
    ("GE", "GE Aerospace"), ("BA", "Boeing"),
]


US_LOOKUP = {ticker: name for ticker, name in US_QUICK_POOL}


def get_full_market_pool():
    rows = []
    if twstock is not None:
        try:
            for code, info in twstock.codes.items():
                code = str(code).strip()
                if not re.fullmatch(r"\d{4}", code):
                    continue
                market = str(getattr(info, "market", ""))
                kind = str(getattr(info, "type", getattr(info, "security_type", "")))
                name = str(getattr(info, "name", code))
                if market not in ("上市", "上櫃"):
                    continue
                if kind and "股票" not in kind:
                    continue
                suffix = ".TW" if market == "上市" else ".TWO"
                rows.append((code, name, suffix))
        except Exception:
            rows = []

    if not rows:
        rows = []

    dedup = {code: (code, name, suffix) for code, name, suffix in rows}
    return sorted(dedup.values(), key=lambda x: x[0])


def market_lookup():
    return {code: (name, suffix) for code, name, suffix in get_full_market_pool()}


def resolve_stock_name(stock_id: str) -> str:
    lookup = market_lookup()
    if stock_id in lookup:
        return lookup[stock_id][0]
    return stock_id


def suffix_candidates(stock_id: str):
    lookup = market_lookup()
    if stock_id in lookup and lookup[stock_id][1] in (".TW", ".TWO"):
        return [lookup[stock_id][1]]
    return [".TW", ".TWO"]


def clean_price_frame(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = [c for c in ["Close", "High", "Low"] if c in df.columns]
    if len(needed) < 3:
        return pd.DataFrame()
    df = df.dropna(subset=needed)
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    else:
        df["Volume"] = df["Volume"].fillna(0)
    return df


def fetch_stock_df(stock_id: str, interval="1d", period="6mo"):
    for suffix in suffix_candidates(stock_id):
        try:
            df = yf.download(
                f"{stock_id}{suffix}",
                period=period,
                interval=interval,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            df = clean_price_frame(df)
            if len(df) >= 25:
                return df
        except Exception:
            pass
    return pd.DataFrame()


def _extract_symbol_frame(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    try:
        if not isinstance(raw.columns, pd.MultiIndex):
            df = raw.copy()
        elif symbol in raw.columns.get_level_values(0):
            df = raw[symbol].copy()
        elif symbol in raw.columns.get_level_values(1):
            df = raw.xs(symbol, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
        return clean_price_frame(df)
    except Exception:
        return pd.DataFrame()


def calculate_indicators(df: pd.DataFrame) -> dict:
    df = df.dropna(subset=["Close", "High", "Low"]).copy()
    if len(df) < 25:
        raise ValueError("Insufficient valid price data")

    close = df["Close"].squeeze().astype(float)
    high = df["High"].squeeze().astype(float)
    low = df["Low"].squeeze().astype(float)
    volume = df["Volume"].squeeze().fillna(0).astype(float)

    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(min(60, len(close))).mean()

    std20 = close.rolling(20).std()
    bb_up = ma20 + 2 * std20
    bb_low = ma20 - 2 * std20

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    low9 = low.rolling(9).min()
    high9 = high.rolling(9).max()
    rsv = (close - low9) / (high9 - low9 + 1e-10) * 100.0
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    macd = dif.ewm(span=9, adjust=False).mean()
    osc = dif - macd

    prev_close = close.shift(1).fillna(close)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    vol_ma20 = volume.rolling(20).mean()

    return {
        "c_now": float(close.iloc[-1]),
        "c_prev": float(close.iloc[-2]),
        "ma5": float(ma5.iloc[-1]),
        "ma20": float(ma20.iloc[-1]),
        "ma60": float(ma60.iloc[-1]),
        "bb_up": float(bb_up.iloc[-1]),
        "bb_low": float(bb_low.iloc[-1]),
        "rsi": float(rsi.iloc[-1]),
        "k_now": float(k.iloc[-1]),
        "d_now": float(d.iloc[-1]),
        "k_prev": float(k.iloc[-2]),
        "d_prev": float(d.iloc[-2]),
        "dif_now": float(dif.iloc[-1]),
        "macd_now": float(macd.iloc[-1]),
        "osc_now": float(osc.iloc[-1]),
        "atr": float(atr.iloc[-1]) if math.isfinite(float(atr.iloc[-1])) else float(close.iloc[-1]) * 0.02,
        "vol_now": float(volume.iloc[-1]),
        "vol_ma20": float(vol_ma20.iloc[-1]) if float(vol_ma20.iloc[-1]) > 0 else 1.0,
    }


def evaluate_score(ind: dict) -> dict:
    score = 0.0
    bull_signals, bear_signals = [], []

    c = ind["c_now"]
    ma5, ma20, ma60 = ind["ma5"], ind["ma20"], ind["ma60"]

    if c > ma5 > ma20 > ma60:
        score += 1.5
        bull_signals.append("Price > MA5 > MA20 > MA60 (+1.5)")
    elif c > ma20:
        score += 1.0
        bull_signals.append("Price above MA20 (+1.0)")
    elif c < ma5 < ma20 < ma60:
        score -= 1.5
        bear_signals.append("Price < MA5 < MA20 < MA60 (-1.5)")
    else:
        score -= 1.0
        bear_signals.append("Price below MA20 (-1.0)")

    rsi = ind["rsi"]
    if 55 <= rsi <= 75:
        score += 1.0
        bull_signals.append("RSI between 55 and 75 (+1.0)")
    elif rsi < 30:
        score += 1.0
        bull_signals.append("Oversold RSI, possible rebound (+1.0)")
    elif rsi > 80:
        score -= 1.0
        bear_signals.append("Overbought RSI (-1.0)")
    elif rsi < 45:
        score -= 0.5
        bear_signals.append("Weak RSI momentum (-0.5)")

    k_n, d_n = ind["k_now"], ind["d_now"]
    k_p, d_p = ind["k_prev"], ind["d_prev"]
    if k_p < d_p and k_n > d_n:
        score += 1.0
        bull_signals.append("KD golden cross (K crossed above D) (+1.0)")
    elif k_n > d_n:
        score += 0.5
        bull_signals.append("K is above D (+0.5)")
    elif k_p > d_p and k_n < d_n:
        score -= 1.0
        bear_signals.append("KD death cross (K crossed below D) (-1.0)")
    else:
        score -= 0.5
        bear_signals.append("K is at or below D (-0.5)")

    if ind["dif_now"] > ind["macd_now"]:
        score += 1.0
        bull_signals.append("MACD bullish momentum (+1.0)")
    else:
        score -= 1.0
        bear_signals.append("MACD bearish momentum (-1.0)")

    vol_ratio = ind["vol_now"] / ind["vol_ma20"]
    if vol_ratio >= 1.5 and c > ind["c_prev"]:
        score += 1.0
        bull_signals.append(f"Price rose on {vol_ratio:.1f}× the 20-period average volume (+1.0)")
    elif c < ind["bb_low"]:
        score += 0.5
        bull_signals.append("Price below the lower Bollinger Band (+0.5)")
    elif c > ind["bb_up"]:
        score -= 0.5
        bear_signals.append("Price above the upper Bollinger Band (-0.5)")

    final_score = max(-5.0, min(5.0, round(score, 1)))
    return {
        "score": final_score,
        "bull_pct": (final_score + 5.0) / 10.0 * 100.0,
        "bull_signals": bull_signals,
        "bear_signals": bear_signals,
        "vol_ratio": vol_ratio,
    }


def build_trading_strategy(ind: dict, ev: dict) -> dict:
    c = ind["c_now"]
    ma5, ma20, ma60 = ind["ma5"], ind["ma20"], ind["ma60"]
    rsi, score, vol_ratio = ind["rsi"], ev["score"], ev["vol_ratio"]
    atr = max(ind["atr"], c * 0.01)
    stop = max(ma20, c - 2.0 * atr) if c > ma20 else c - 2.0 * atr
    target = max(ind["bb_up"], c * 1.06)
    buy_low, buy_high = min(ma5, ma20), max(ma5, ma20)

    if score >= 3.0 and c > ma20:
        stance = "🟢 Bullish / hold"
        new_entry = f"Avoid chasing the price. If it pulls back to the {buy_low:.2f} to {buy_high:.2f} range and steadies, consider buying in stages."
        holding = f"Hold for now. Consider taking some profits near {target:.2f}. Trim or close the position if the price falls below {stop:.2f}."
    elif score >= 1.5 and c > ma20:
        stance = "🟡 Buy on a pullback"
        new_entry = f"Wait for a pullback toward the {buy_low:.2f} to {buy_high:.2f} range. If the price steadies, consider buying in stages."
        holding = f"You can keep holding at your current position size. Trim it if the price falls below MA20 ({ma20:.2f}) and use {stop:.2f} as the stop level."
    elif score >= 0.5:
        stance = "🟡 Small position / wait for confirmation"
        new_entry = f"Start small. Add only if the price holds above MA20 ({ma20:.2f}) and volume picks up."
        holding = f"Hold for now and trim the position if the price falls below {ma20:.2f}."
    elif score <= -2.5:
        stance = "🔴 Bearish / avoid new entries"
        new_entry = f"Wait until the price moves back above MA20 ({ma20:.2f}) and both KD and MACD improve."
        holding = f"Use rebounds to trim the position. Exit if the price falls below {stop:.2f}."
    elif score <= -0.5:
        stance = "🟠 Weak / wait"
        new_entry = f"Reassess once the price steadies and moves back above MA20 ({ma20:.2f})."
        holding = f"Keep the position small and trim it if the price falls below {stop:.2f}. Reassess once the price moves back above MA20."
    else:
        stance = "⚪ Range-bound"
        new_entry = f"Consider an entry only near the {buy_low:.2f} to {buy_high:.2f} range. Reassess if the price breaks out of its range."
        holding = f"Keep your current position size. Exit if the price falls below {stop:.2f} and consider taking some profits near {target:.2f}."

    warns = []
    if rsi >= 75:
        warns.append("RSI is high. Avoid chasing the price.")
    if vol_ratio >= 2.0:
        warns.append("Volume is unusually high. Watch for larger price swings next session.")
    if c < ma60:
        warns.append("The price is below MA60, a sign of a weak medium-term trend.")

    return {
        "stance": stance,
        "new_entry": new_entry,
        "holding": holding,
        "warning": " ".join(warns) if warns else "No additional technical warnings.",
        "stop": stop,
        "target": target,
    }


def resolve_name_by_market(stock_id: str, market: str) -> str:
    sid = stock_id.strip().upper()
    if market == "US Stock":
        if sid in US_LOOKUP:
            return US_LOOKUP[sid]
        try:
            info = yf.Ticker(sid).info
            name = info.get("shortName") or info.get("longName")
            if name:
                return str(name)
        except Exception:
            pass
        return sid
    try:
        return resolve_stock_name(sid)
    except Exception:
        return sid


def fetch_market_df(stock_id: str, market: str, interval: str = "1d", period: str = "6mo") -> pd.DataFrame:
    """Shared market-data loader. Taiwan stocks use .TW/.TWO; U.S. stocks use Yahoo tickers directly."""
    sid = stock_id.strip().upper()
    if market == "US Stock":
        try:
            df = yf.download(
                sid,
                period=period,
                interval=interval,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                return pd.DataFrame()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            required = [c for c in ["Close", "High", "Low"] if c in df.columns]
            if len(required) < 3:
                return pd.DataFrame()
            df = df.dropna(subset=required).copy()
            if "Volume" not in df.columns:
                df["Volume"] = 0.0
            else:
                df["Volume"] = df["Volume"].fillna(0)
            return df
        except Exception:
            return pd.DataFrame()

    # Taiwan stocks: use the existing retrieval function
    try:
        # Some versions of fetch_stock_df are async; the Streamlit version is normally synchronous.
        result = fetch_stock_df(sid, interval=interval, period=period)
        return result
    except TypeError:
        return pd.DataFrame()


def get_us_index_overview() -> list[dict]:
    indexes = [
        ("SPY", "S&P 500"),
        ("QQQ", "Nasdaq 100"),
        ("DIA", "Dow Jones"),
        ("IWM", "Russell 2000"),
    ]
    result = []
    for ticker, label in indexes:
        df = fetch_market_df(ticker, "US Stock", interval="1d", period="1y")
        if df.empty or len(df) < 25:
            continue
        try:
            ind = calculate_indicators(df)
            ev = evaluate_score(ind)
            pct = (ind["c_now"] - ind["c_prev"]) / max(ind["c_prev"], 1e-9) * 100
            trend = (
                "🟢 Bullish" if ind["c_now"] > ind["ma20"] > ind["ma60"]
                else "🔴 Bearish" if ind["c_now"] < ind["ma20"] < ind["ma60"]
                else "🟡 Mixed"
            )
            result.append({
                "ticker": ticker,
                "name": label,
                "price": round(ind["c_now"], 2),
                "pct_ch": round(pct, 2),
                "score": ev["score"],
                "rsi": round(ind["rsi"], 1),
                "trend": trend,
            })
        except Exception:
            continue
    return result


def run_us_scan() -> dict:
    """U.S. radar: scan a representative high-liquidity stock universe. Individual stock analysis is not limited to this list."""
    rows = []
    above_ma20 = 0
    total = 0

    for ticker, name in US_QUICK_POOL:
        df = fetch_market_df(ticker, "US Stock", interval="1d", period="6mo")
        if df.empty or len(df) < 25:
            continue
        try:
            ind = calculate_indicators(df)
            ev = evaluate_score(ind)
            total += 1
            if ind["c_now"] > ind["ma20"]:
                above_ma20 += 1

            pct_ch = (ind["c_now"] - ind["c_prev"]) / max(ind["c_prev"], 1e-9) * 100
            item = {
                "ticker": ticker,
                "name": name,
                "price": ind["c_now"],
                "pct_ch": pct_ch,
                "score": ev["score"],
                "rsi": ind["rsi"],
                "vol_ratio": ev["vol_ratio"],
                "ma20": ind["ma20"],
                "ma60": ind["ma60"],
            }
            rows.append(item)
        except Exception:
            continue

    strong = [r for r in rows if r["score"] >= 1.5 and r["price"] > r["ma20"]]
    pullback = [r for r in rows if 0 <= r["score"] < 2.0 and r["price"] > r["ma60"] and r["pct_ch"] < 0]
    strong.sort(key=lambda r: r["score"], reverse=True)
    pullback.sort(key=lambda r: r["score"], reverse=True)

    return {
        "rows": rows,
        "strong": strong,
        "pullback": pullback,
        "above_ma20": above_ma20,
        "total": total,
        "time": datetime.datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
    }


def first_stage_market_scan(limit=FIRST_STAGE_KEEP):
    pool = get_full_market_pool()
    candidates = []
    above_ma20 = 0
    valid_total = 0

    for start in range(0, len(pool), BATCH_SIZE):
        chunk = pool[start:start+BATCH_SIZE]
        symbols = [code + suffix for code, _, suffix in chunk if suffix]
        if not symbols:
            continue
        try:
            raw = yf.download(
                tickers=" ".join(symbols),
                period="3mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
        except Exception:
            continue

        for code, name, suffix in chunk:
            if not suffix:
                continue
            df = _extract_symbol_frame(raw, code + suffix)
            if len(df) < 25:
                continue
            try:
                close = df["Close"].astype(float)
                volume = df["Volume"].fillna(0).astype(float)
                c = float(close.iloc[-1])
                ma5 = float(close.tail(5).mean())
                ma20 = float(close.tail(20).mean())
                ret5 = (c / float(close.iloc[-6]) - 1) * 100
                ret20 = (c / float(close.iloc[-21]) - 1) * 100
                vol20 = float(volume.tail(20).mean())
                vol_ratio = float(volume.iloc[-1] / vol20) if vol20 > 0 else 0.0
                avg_turnover = float((close.tail(20) * volume.tail(20)).mean())
                if not all(map(math.isfinite, [c, ma5, ma20, ret5, ret20, vol_ratio, avg_turnover])):
                    continue

                valid_total += 1
                if c > ma20:
                    above_ma20 += 1
                if avg_turnover < MIN_AVG_TURNOVER:
                    continue

                fast_score = 0.0
                fast_score += 2.0 if c > ma20 else -1.0
                fast_score += 1.0 if ma5 > ma20 else 0.0
                fast_score += max(-1.0, min(2.0, ret20 / 8.0))
                fast_score += max(-0.5, min(1.5, ret5 / 5.0))
                fast_score += max(0.0, min(1.5, vol_ratio - 1.0))

                candidates.append({
                    "ticker": code, "name": name, "suffix": suffix,
                    "fast_score": fast_score, "ret5": ret5, "ret20": ret20,
                    "vol_ratio": vol_ratio, "price": c,
                })
            except Exception:
                continue

    candidates.sort(key=lambda x: (x["fast_score"], x["ret20"], x["vol_ratio"]), reverse=True)
    return candidates[:limit], above_ma20, valid_total


def fetch_candidate_frames(candidates, period="6mo"):
    """Batch-download stage-two candidates to avoid sending 50 separate Yahoo requests."""
    result = {}
    for start in range(0, len(candidates), BATCH_SIZE):
        chunk = candidates[start:start+BATCH_SIZE]
        symbols = [c["ticker"] + c["suffix"] for c in chunk if c.get("suffix")]
        if not symbols:
            continue
        try:
            raw = yf.download(
                tickers=" ".join(symbols),
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
        except Exception:
            continue
        for cand in chunk:
            symbol = cand["ticker"] + cand.get("suffix", "")
            df = _extract_symbol_frame(raw, symbol)
            if len(df) >= 25:
                result[cand["ticker"]] = df
    return result


def run_full_market_scan():
    candidates, above_ma20, valid_total = first_stage_market_scan(FIRST_STAGE_KEEP)
    strong, pullback = [], []
    frames = fetch_candidate_frames(candidates, period="6mo")

    for cand in candidates:
        df = frames.get(cand["ticker"], pd.DataFrame())
        if df.empty:
            df = fetch_stock_df(cand["ticker"], "1d", "6mo")
        if df.empty:
            continue
        try:
            ind = calculate_indicators(df)
            ev = evaluate_score(ind)
            pct_ch = (ind["c_now"] - ind["c_prev"]) / max(ind["c_prev"], 1e-10) * 100
            row = {
                "Ticker": cand["ticker"],
                "Name": cand["name"],
                "Current Price": round(ind["c_now"], 2),
                "Score": ev["score"],
                "RSI": round(ind["rsi"], 1),
                "20D Return %": round(cand["ret20"], 1),
                "Volume Ratio": round(cand["vol_ratio"], 2),
                "Stage-1 Score": round(cand["fast_score"], 2),
            }
            if ev["score"] >= STRONG_BULL_SCORE and ind["c_now"] > ind["ma20"]:
                strong.append(row)
            elif PULLBACK_MIN_SCORE <= ev["score"] < STRONG_BULL_SCORE and ind["c_now"] > ind["ma60"] and pct_ch < 0:
                pullback.append(row)
        except Exception:
            continue

    strong.sort(key=lambda x: x["Score"], reverse=True)
    pullback.sort(key=lambda x: x["Score"], reverse=True)

    return {
        "strong": pd.DataFrame(strong),
        "pullback": pd.DataFrame(pullback),
        "above_ma20": above_ma20,
        "valid_total": valid_total,
        "candidates": len(candidates),
        "updated": datetime.datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
    }


def fetch_fundamentals(stock_id: str, market: str = "TW Stock") -> dict:
    """Retrieve available fundamentals; return an empty result if Yahoo has no data so technical analysis can still run."""
    out = {}
    if market == "US Stock":
        symbol = stock_id.strip().upper()
    else:
        suffixes = suffix_candidates(stock_id)
        if not suffixes:
            return out
        symbol = f"{stock_id}{suffixes[0]}"
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:
        return out

    fields = {
        "marketCap": "Market Cap",
        "trailingPE": "P/E (TTM)",
        "forwardPE": "Forward P/E",
        "priceToBook": "Price-to-Book",
        "revenueGrowth": "Revenue Growth",
        "earningsGrowth": "Earnings Growth",
        "returnOnEquity": "ROE",
        "debtToEquity": "Debt-to-Equity",
        "profitMargins": "Profit Margin",
        "dividendYield": "Dividend Yield",
    }
    for key, label in fields.items():
        value = info.get(key)
        if value is not None:
            out[label] = value
    return out


def build_ai_payload(stock_id: str, stock_name: str, interval_label: str, ind: dict, ev: dict, strategy: dict, fundamentals: dict) -> dict:
    return {
        "Stock": f"{stock_name} ({stock_id})",
        "Chart Interval": interval_label,
        "Data Time": datetime.datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "Technical Data": {
            "Current Price": round(ind["c_now"], 2),
            "Previous Close": round(ind["c_prev"], 2),
            "MA5": round(ind["ma5"], 2),
            "MA20": round(ind["ma20"], 2),
            "MA60": round(ind["ma60"], 2),
            "Upper Bollinger Band": round(ind["bb_up"], 2),
            "Lower Bollinger Band": round(ind["bb_low"], 2),
            "RSI": round(ind["rsi"], 1),
            "K": round(ind["k_now"], 1),
            "D": round(ind["d_now"], 1),
            "DIF": round(ind["dif_now"], 3),
            "MACD": round(ind["macd_now"], 3),
            "ATR": round(ind["atr"], 2),
            "Volume Ratio": round(ev["vol_ratio"], 2),
            "Quantitative Score": ev["score"],
            "Bullish Strength %": round(ev["bull_pct"], 0),
            "Bullish Signals": ev["bull_signals"],
            "Bearish Signals": ev["bear_signals"],
        },
        "Quantitative Strategy": {
            "Stance": strategy["stance"],
            "New Entry": strategy["new_entry"],
            "Existing Position": strategy["holding"],
            "Risk Note": strategy["warning"],
            "Stop Reference": round(strategy["stop"], 2),
            "Target Reference": round(strategy["target"], 2),
        },
        "Available Fundamentals": fundamentals,
    }


def generate_ai_advice(
    stock_id: str, stock_name: str, interval_label: str, ind: dict, ev: dict,
    strategy: dict, market: str = "TW Stock", *, api_key=None, model=None,
) -> str:
    api_key = api_key or get_secret("OPENAI_API_KEY")
    model = model or get_secret("OPENAI_MODEL", "gpt-6-luna")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    if OpenAI is None:
        raise RuntimeError("The openai package is not installed. Please update requirements.txt.")

    fundamentals = fetch_fundamentals(stock_id, market)
    payload = build_ai_payload(stock_id, stock_name, interval_label, ind, ev, strategy, fundamentals)

    instructions = """
You are a stock research assistant. Analyze only the quantitative technical data and the available fundamental summary provided by the user.

Do not pretend to know real-time news, institutional trading flows, detailed financial statements, or price data that were not provided.
Write clearly and specifically in English, and do not guarantee investment returns.

Use the following structure:

## ⚡ Short-Term View
- Trend assessment:
- New-entry approach:
- Existing-position approach:
- Key support / weakening conditions:
- Short-term risks:

## 🌳 Long-Term View
- Medium- to long-term trend:
- Available fundamental information:
- Suitable approach:
- Conditions that would strengthen the long-term view:
- Long-term risks:

## 🎯 AI Summary
Summarize the overall view in 2–4 sentences as bullish, neutral, or bearish, and identify the most important condition to monitor.

Treat short term as several days to several weeks, and long term as several months or longer.
If fundamental data is insufficient, explicitly state "Insufficient fundamental data" rather than using technical indicators as a substitute for full fundamental analysis.
"""

    with OpenAI(api_key=api_key, timeout=45, max_retries=1) as client:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=json.dumps(payload, ensure_ascii=False),
            store=False,
        )
        return response.output_text.strip()
