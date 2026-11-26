"""Telegram interface for I-Cheng Stock Bot."""

import asyncio
from collections import OrderedDict
from contextlib import closing, suppress
from datetime import datetime
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
import time
import warnings

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatType
from telegram.error import BadRequest, InvalidToken
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

import stock_analysis as analysis


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "scan_cache.db"
FAV_FILE = ROOT / "favorites.json"
MARKETS = {"tw": "TW Stock", "us": "US Stock"}
INTERVALS = {
    "1d": ("Daily", "5y"), "1wk": ("Weekly", "10y"),
    "60m": ("60m", "1y"), "15m": ("15m", "1mo"), "5m": ("5m", "1mo"),
}
CHART_RANGES = {"6 months": 126, "1 year": 252, "3 years": 756, "5 years": 1260, "All": None}
SCAN_TTL = 30 * 60
QUOTE_TTL = 180
PAGE_SIZE = 8
AI_TEXT_COMMAND = re.compile(r"^[\s\u200b\ufeff]*/ai(?:@(?P<bot>\w+))?(?=\s|$)(?P<args>.*)$", re.IGNORECASE | re.DOTALL)
LOG = logging.getLogger(__name__)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", message=r".*inplace keyword.*deprecated.*", module=r"yfinance\..*")

MAIN_TEXT = (
    "📈 I-Cheng Stock Bot · Taiwan and U.S. stocks\n\n"
    "🔍 /check 2330 or /check NVDA · Stock analysis and charts\n"
    "📊 /buy tw or /buy us · Market breadth and screening\n"
    "⭐ /fav · Watchlist · /add AAPL · /remove AAPL\n"
    "✨ /ai NVDA · AI analysis for authorized accounts\n"
    "📖 /point · Technical scoring rules"
)

SCORING_TEXT = (
    "📖 Taiwan and U.S. technical scoring (−5 to +5)\n\n"
    "1. Moving averages · Bullish alignment +1.5, above MA20 +1.0, "
    "bearish alignment −1.5, at or below MA20 −1.0.\n"
    "2. RSI (14) · 55–75 or below 30 +1.0, above 80 −1.0, otherwise below 45 −0.5.\n"
    "3. KD (9) · Golden cross +1.0, K above D +0.5, death cross −1.0, K at or below D −0.5.\n"
    "4. MACD · DIF above the signal line +1.0, otherwise −1.0.\n"
    "5. Volume and Bollinger Bands · Up on ≥1.5× average volume +1.0, "
    "below lower band +0.5, above upper band −0.5."
)


def keyboard(*rows):
    return InlineKeyboardMarkup(rows)


def button(label, data):
    return InlineKeyboardButton(label, callback_data=data)


def stock_button(symbol, label=None):
    return button(label or symbol, f"tab:{symbol}:1d:summary")


HOME = button("🏠 Main menu", "back_main")


def main_keyboard():
    return keyboard(
        (stock_button("2330", "TSMC · 2330"), stock_button("2454", "MediaTek · 2454")),
        (stock_button("NVDA"), stock_button("AAPL"), stock_button("MU")),
        (button("🇹🇼 Taiwan screening", "buy_menu"), button("🇺🇸 U.S. market", "scan:us:overview:0")),
        (button("⭐ Watchlist", "open_fav"), button("📖 Scoring", "open_point")),
    )


def parse_symbol(value):
    symbol = value.strip().upper()
    if re.fullmatch(r"[0-9]{4,6}[A-Z]?(?:\.TWO?)?", symbol):
        return symbol.split(".", 1)[0], "tw"
    if len(symbol) <= 10 and re.fullmatch(r"\^?[A-Z][A-Z0-9]*(?:[-.][A-Z0-9]+)*", symbol):
        return symbol, "us"
    raise ValueError("Enter a Taiwan or Yahoo Finance U.S. ticker, e.g. 2330, 006208, or NVDA.")


def load_favorites():
    try:
        saved = json.loads(FAV_FILE.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(saved, dict):
        raise ValueError("Invalid watchlist file")
    return saved


def chat_favorites(saved, chat_id):
    symbols = []
    for item in saved.get(str(chat_id), []):
        if isinstance(item, str):
            with suppress(ValueError):
                symbols.append(parse_symbol(item)[0])
    return list(dict.fromkeys(symbols))


def change_favorite(chat_id, symbol, *, remove=False):
    saved = load_favorites()
    items = chat_favorites(saved, chat_id)
    if remove:
        if symbol not in items:
            return False
        items.remove(symbol)
    else:
        if symbol in items:
            return False
        items.append(symbol)
    saved[str(chat_id)] = items
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=FAV_FILE.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            json.dump(saved, temp, ensure_ascii=False)
        temp_path.replace(FAV_FILE)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return True


def paged_rows(items, page, destination):
    last_page = max(0, (len(items) - 1) // PAGE_SIZE)
    page = min(last_page, max(0, page))
    start = page * PAGE_SIZE
    navigation = []
    if page > 0:
        navigation.append(button("◀ Previous", f"{destination}:{page - 1}"))
    if page < last_page:
        navigation.append(button("Next ▶", f"{destination}:{page + 1}"))
    return items[start : start + PAGE_SIZE], navigation


def watchlist_view(chat_id, page=0):
    items = chat_favorites(load_favorites(), chat_id)
    visible, navigation = paged_rows(items, page, "fav")
    rows = []
    for symbol in visible:
        market = parse_symbol(symbol)[1]
        name = analysis.US_LOOKUP.get(symbol, symbol) if market == "us" else analysis.resolve_stock_name(symbol)
        label = name if name == symbol else f"{symbol} · {name}"
        rows.append((stock_button(symbol, f"{market.upper()} · {label}"[:60]), button("Remove", f"rmfav:{symbol}:{page}")))
    if navigation:
        rows.append(navigation)
    rows.append((HOME,))
    detail = "Select a ticker to open its analysis." if items else "Use /add 2330 or /add NVDA to add a ticker."
    return f"⭐ Watchlist · {len(items)} tickers\n{detail}", keyboard(*rows)


def get_quote(symbol, market, interval):
    label, period = INTERVALS[interval]
    frame = analysis.fetch_market_df(symbol, MARKETS[market], interval, period)
    if len(frame) < 25:
        return None
    indicators = analysis.calculate_indicators(frame)
    score = analysis.evaluate_score(indicators)
    return (
        frame, analysis.resolve_name_by_market(symbol, MARKETS[market]), label,
        indicators, score, analysis.build_trading_strategy(indicators, score),
    )


async def quote_for(app, symbol, market, interval, *, refresh=False):
    cache = app.bot_data["quotes"]
    key = (symbol, market, interval)
    saved = cache.get(key)
    if not refresh and saved and time.monotonic() - saved[0] < QUOTE_TTL:
        cache.move_to_end(key)
        return saved[1]
    quote = await asyncio.to_thread(get_quote, symbol, market, interval)
    if quote is not None:
        cache[key] = (time.monotonic(), quote)
        cache.move_to_end(key)
        if len(cache) > 64:
            cache.popitem(last=False)
    return quote


def report_text(symbol, market, quote, tab):
    _, name, label, ind, ev, strategy = quote
    price = ind["c_now"]
    change = (price - ind["c_prev"]) / max(ind["c_prev"], 1e-10) * 100
    currency = "US$" if market == "us" else "NT$"
    heading = f"{market.upper()} · {name} ({symbol}) · {label}\n{currency}{price:,.2f} ({change:+.2f}%)"
    if tab == "signals":
        bullish = "\n".join(f"• {item}" for item in ev["bull_signals"]) or "None"
        bearish = "\n".join(f"• {item}" for item in ev["bear_signals"]) or "None"
        detail = f"🟢 Bullish signals\n{bullish}\n\n🔴 Bearish signals\n{bearish}"
    elif tab == "technical":
        detail = (
            f"MA5 {ind['ma5']:.2f}  ·  MA20 {ind['ma20']:.2f}  ·  MA60 {ind['ma60']:.2f}\n"
            f"Bollinger bands: {ind['bb_low']:.2f}–{ind['bb_up']:.2f}\n"
            f"RSI {ind['rsi']:.1f}  ·  K {ind['k_now']:.1f}  ·  D {ind['d_now']:.1f}\n"
            f"DIF {ind['dif_now']:.3f}  ·  MACD {ind['macd_now']:.3f}  ·  ATR {ind['atr']:.2f}\n"
            f"Volume ratio {ev['vol_ratio']:.2f}×"
        )
    elif tab == "risk":
        risk = abs(price - strategy["stop"]) / max(price, 1e-10) * 100
        reward = abs(strategy["target"] - price) / max(price, 1e-10) * 100
        detail = (
            f"Stop level {strategy['stop']:.2f} (−{risk:.1f}%)\n"
            f"Price target {strategy['target']:.2f} (+{reward:.1f}%)\n"
            f"Reward / risk {reward / max(risk, 0.5):.1f} : 1\n\n{strategy['warning']}"
        )
    else:
        detail = (
            f"Technical score {ev['score']:+.1f} / 5  ·  Bullish strength {ev['bull_pct']:.0f}%\n"
            f"RSI {ind['rsi']:.1f}  ·  Volume ratio {ev['vol_ratio']:.2f}×\n\n"
            f"{strategy['stance']}\n"
            f"Entry: {strategy['new_entry']}\n"
            f"Holding: {strategy['holding']}\n"
            f"Risk: {strategy['warning']}"
        )
    return f"{heading}\n\n{detail}"


def report_keyboard(symbol, interval, tab):
    tabs = (("Summary", "summary"), ("Technical", "technical"), ("Signals", "signals"), ("Risk", "risk"))
    return keyboard(
        tuple(button(f"{'● ' if tab == key else ''}{label}", f"tab:{symbol}:{interval}:{key}") for label, key in tabs),
        tuple(button(f"{'● ' if interval == key else ''}{label}", f"tab:{symbol}:{key}:{tab}") for key, (label, _) in INTERVALS.items()),
        (button("📈 Chart", f"chart_menu:{symbol}:{interval}"), button("✨ AI analysis", f"ai:{symbol}:{interval}")),
        (button("⭐ Add", f"addfav:{symbol}"), button("🔄 Refresh", f"refresh:{symbol}:{interval}:{tab}"),
         button("Close", "close_panel"), HOME),
    )


def chart_png(symbol, interval, frame, range_index):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    range_label, limit = list(CHART_RANGES.items())[range_index]
    data = (frame if limit is None else frame.tail(limit)).dropna(subset=["Open"])
    if data.empty:
        raise ValueError("No candle data is available.")
    positions = np.arange(len(data))
    bull = data["Close"] >= data["Open"]
    colors = np.where(bull, "#137e68", "#c44343")

    figure = Figure(figsize=(10, 5), dpi=135, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    axis.vlines(positions, data["Low"], data["High"], colors=colors, linewidth=0.65)
    bottom = data[["Open", "Close"]].min(axis=1)
    minimum_body = (data["High"].max() - data["Low"].min()) * 0.0008
    axis.bar(positions, (data["Close"] - data["Open"]).abs().clip(lower=minimum_body),
             bottom=bottom, width=0.7, color=colors, linewidth=0)
    for period, color in ((5, "#b98518"), (20, "#2968ba"), (60, "#8054a1")):
        average = data["Close"].rolling(min(period, len(data))).mean()
        axis.plot(positions, average, label=f"MA{period}", linewidth=1.05, color=color)
    ticks = np.linspace(0, len(data) - 1, min(7, len(data)), dtype=int)
    date_format = "%m-%d %H:%M" if interval.endswith("m") else "%Y-%m-%d"
    axis.set_xticks(ticks, labels=data.index[ticks].strftime(date_format))
    axis.set_title(f"{symbol} · {INTERVALS[interval][0]} · {range_label} ({len(data)} candles)", loc="left")
    axis.set_ylabel("Price")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper left", ncols=3)
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def db_init():
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS web_tw_scan ("
            "id INTEGER PRIMARY KEY CHECK (id = 1), timestamp REAL NOT NULL, snapshot TEXT NOT NULL)"
        )


def read_tw_scan():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        row = conn.execute("SELECT timestamp, snapshot FROM web_tw_scan WHERE id = 1").fetchone()
    return (row[0], json.loads(row[1])) if row else None


def save_tw_scan(timestamp, snapshot):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            "INSERT INTO web_tw_scan (id, timestamp, snapshot) VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET timestamp=excluded.timestamp, snapshot=excluded.snapshot",
            (timestamp, json.dumps(snapshot, ensure_ascii=False, allow_nan=False)),
        )


def compute_scan(market):
    if market == "us":
        snapshot = analysis.run_us_scan()
        if not snapshot["total"]:
            raise ValueError("No usable U.S. market data was returned.")
        return {
            "strong": snapshot["strong"], "pullback": snapshot["pullback"],
            "above_ma20": snapshot["above_ma20"], "total": snapshot["total"],
            "time": snapshot["time"], "indexes": analysis.get_us_index_overview(),
        }
    snapshot = analysis.run_full_market_scan()
    if not snapshot["valid_total"]:
        raise ValueError("No usable Taiwan market data was returned.")
    return {
        "strong": json.loads(snapshot["strong"].to_json(orient="records", force_ascii=False, double_precision=12)),
        "pullback": json.loads(snapshot["pullback"].to_json(orient="records", force_ascii=False, double_precision=12)),
        "above_ma20": snapshot["above_ma20"], "total": snapshot["valid_total"],
        "time": snapshot["updated"], "candidates": snapshot["candidates"],
    }


async def get_scan(app, market, *, refresh=False):
    requested = time.time()
    async with app.bot_data["scan_locks"][market]:
        saved = read_tw_scan() if market == "tw" else app.bot_data.get("us_scan")
        if saved and (saved[0] >= requested or (not refresh and requested - saved[0] < SCAN_TTL)):
            return saved[1], False
        try:
            snapshot = await asyncio.to_thread(compute_scan, market)
        except Exception as error:
            LOG.warning("%s scan failed (%s)", market, type(error).__name__)
            return (saved[1] if saved else None), True
        timestamp = time.time()
        if market == "tw":
            save_tw_scan(timestamp, snapshot)
        else:
            app.bot_data["us_scan"] = (timestamp, snapshot)
        return snapshot, False


def scan_controls(market, navigation=()):
    rows = [
        (button("Overview", f"scan:{market}:overview:0"), button("Strong", f"scan:{market}:strong:0"),
         button("Pullbacks", f"scan:{market}:pullback:0")),
    ]
    if navigation:
        rows.append(navigation)
    rows.append((button("🔄 Refresh", f"scan:{market}:refresh:0"), HOME))
    return rows


def scan_view(market, section, page, snapshot, stale):
    title = "🇹🇼 Taiwan market screening" if market == "tw" else "🇺🇸 U.S. market overview"
    if snapshot is None:
        return f"{title}\n\nMarket data is unavailable. Try refreshing in a moment.", keyboard(*scan_controls(market))
    text = [title, f"Updated {snapshot['time']} (Taipei)"]
    if stale:
        text.append("Refresh failed. Showing the previous scan.")
    if section == "overview":
        above, total = snapshot["above_ma20"], snapshot["total"]
        percent = above / total * 100
        text.append(f"\nAbove MA20: {percent:.1f}% ({above}/{total})")
        text.append(f"Strong stocks: {len(snapshot['strong'])}  ·  Pullbacks: {len(snapshot['pullback'])}")
        if market == "tw":
            status = "Broad participation" if percent >= 50 else "Mixed participation" if percent >= 30 else "Weak participation"
            text.append(f"Shortlisted: {snapshot['candidates']}  ·  {status}")
        else:
            text.append(f"Radar universe: {len(analysis.US_QUICK_POOL)} actively traded stocks")
            text.append("\nMajor U.S. index ETFs")
            for row in snapshot["indexes"]:
                text.append(
                    f"{row['ticker']} · {row['name']}  ${row['price']:.2f} ({row['pct_ch']:+.2f}%)\n"
                    f"  {row['trend']}  ·  Score {row['score']:+.1f}  ·  RSI {row['rsi']:.1f}"
                )
            if not snapshot["indexes"]:
                text.append("ETF data is unavailable right now.")
        return "\n".join(text), keyboard(*scan_controls(market))

    rows = snapshot[section]
    group = "Strong stocks" if section == "strong" else "Bullish pullbacks"
    text.append(f"\n{group} · {len(rows)} results")
    visible, navigation = paged_rows(rows, page, f"scan:{market}:{section}")
    ticker_buttons = []
    for row in visible:
        if market == "tw":
            ticker = row["Ticker"]
            text.append(
                f"{ticker} · {row['Name']}  NT${row['Current Price']:.2f}  ·  Score {row['Score']:+.1f}\n"
                f"  RSI {row['RSI']:.1f}  ·  20D {row['20D Return %']:+.1f}%  ·  "
                f"Vol {row['Volume Ratio']:.2f}×  ·  Stage 1 {row['Stage-1 Score']:.2f}"
            )
        else:
            ticker = row["ticker"]
            text.append(
                f"{ticker} · {row['name']}  ${row['price']:.2f} ({row['pct_ch']:+.2f}%)\n"
                f"  Score {row['score']:+.1f}  ·  RSI {row['rsi']:.1f}  ·  Vol {row['vol_ratio']:.2f}×"
            )
        ticker_buttons.append(stock_button(ticker))
    if not visible:
        text.append("No stocks meet the criteria in this scan.")
    links = [ticker_buttons[index : index + 4] for index in range(0, len(ticker_buttons), 4)]
    return "\n".join(text), keyboard(*links, *scan_controls(market, navigation))


async def show_scan(message, app, market, section="overview", page=0):
    refresh = section == "refresh"
    snapshot, stale = await get_scan(app, market, refresh=refresh)
    text, markup = scan_view(market, "overview" if refresh else section, page, snapshot, stale)
    await edit_text(message, text, reply_markup=markup)


async def edit_text(message, text, **kwargs):
    try:
        await message.edit_text(text, **kwargs)
    except BadRequest as error:
        if "message is not modified" not in str(error).lower():
            raise


async def show_report(message, app, symbol, interval, tab, *, refresh=False):
    symbol, market = parse_symbol(symbol)
    quote = await quote_for(app, symbol, market, interval, refresh=refresh)
    text = report_text(symbol, market, quote, tab) if quote else f"No usable {market.upper()} price data for {symbol} ({INTERVALS[interval][0]}). Try another interval or refresh."
    await edit_text(message, text, reply_markup=report_keyboard(symbol, interval, tab))


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(MAIN_TEXT, reply_markup=main_keyboard())


async def cmd_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    try:
        symbol, _ = parse_symbol(context.args[0] if context.args else "")
    except ValueError as error:
        await message.reply_text(f"{error}\nUsage: /check TICKER [1d|1wk|60m|15m|5m]")
        return
    interval = context.args[1].lower() if len(context.args) > 1 else "1d"
    if interval not in INTERVALS:
        await message.reply_text("Choose one of these intervals: 1d, 1wk, 60m, 15m, or 5m.")
        return
    pending = await message.reply_text(f"⏳ Loading {symbol} analysis…")
    await show_report(pending, context.application, symbol, interval, "summary")


async def cmd_market(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    market = context.args[0].lower() if context.args else ("us" if message.text.split()[0].split("@")[0].lower() == "/us" else "tw")
    if market not in MARKETS:
        await message.reply_text("Choose a market: /buy tw or /buy us.")
        return
    pending = await message.reply_text(f"⏳ Loading {market.upper()} market data…")
    await show_scan(pending, context.application, market)


async def cmd_point(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(SCORING_TEXT, reply_markup=keyboard((HOME,)))


async def cmd_favorite(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message, chat = update.effective_message, update.effective_chat
    command = message.text.split()[0].split("@")[0].lower()
    if command == "/fav":
        text, markup = watchlist_view(chat.id)
        await message.reply_text(text, reply_markup=markup)
        return
    try:
        symbol, _ = parse_symbol(context.args[0] if context.args else "")
    except ValueError as error:
        await message.reply_text(str(error))
        return
    remove = command == "/remove"
    changed = change_favorite(chat.id, symbol, remove=remove)
    if remove:
        status = f"Removed {symbol}." if changed else f"{symbol} is absent from your watchlist."
    else:
        status = f"Added {symbol}. Use /fav to view your list." if changed else f"{symbol} is already in your watchlist."
    await message.reply_text(status)


def private_user(update):
    return (
        update.effective_chat is not None
        and update.effective_chat.type == ChatType.PRIVATE
        and update.effective_user is not None
    )


async def cmd_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.effective_message
    if not private_user(update):
        await message.reply_text("Open a private chat with this bot to see your Telegram user ID.")
        return
    await message.reply_text(f"Your Telegram user ID is {update.effective_user.id}.")


async def cmd_ai(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await request_ai(update, context.application, context.args)


async def cmd_ai_from_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    match = context.matches[0]
    if match["bot"] and match["bot"].casefold() != context.bot.username.casefold():
        return
    await request_ai(update, context.application, match["args"].split())


async def request_ai(update, app, args):
    message = update.effective_message
    if not args:
        await message.reply_text("用法：/ai NVDA 或 /ai 2330 1wk")
        return
    try:
        symbol, _ = parse_symbol(args[0])
    except ValueError as error:
        await message.reply_text(str(error))
        return
    interval = args[1].lower() if len(args) == 2 else "1d"
    if len(args) > 2 or interval not in INTERVALS:
        await message.reply_text("請選擇 1d、1wk、60m、15m 或 5m。")
        return
    await send_ai(message, update, app, symbol, interval)


async def send_ai(message, update, app, symbol, interval):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    allowed_ids = {value.strip() for value in os.getenv("TELEGRAM_AI_USER_IDS", "").split(",")}
    if not api_key or not private_user(update) or str(update.effective_user.id) not in allowed_ids:
        await message.reply_text("AI 分析僅供已授權的帳號在 bot 的私人對話中使用。")
        return
    model = os.getenv("OPENAI_MODEL", "").strip() or "gpt-6-luna"
    lock = app.bot_data["ai_lock"]
    if lock.locked():
        await message.reply_text("上一份 AI 分析正在產生，請稍候。")
        return
    async with lock:
        LOG.info("AI request received")
        await generate_ai_message(message, app, symbol, interval, api_key, model)


async def generate_ai_message(message, app, symbol, interval, key, model):
    pending = await message.reply_text(f"⏳ 正在產生 {symbol} 的 AI 分析…")
    stock_id, market = parse_symbol(symbol)
    try:
        quote = await quote_for(app, stock_id, market, interval)
        if quote is None:
            await edit_text(pending, f"No usable price data for {symbol}.")
            return
        _, name, label, ind, score, strategy = quote
        result = await asyncio.to_thread(
            analysis.generate_ai_advice, stock_id, name, label, ind, score, strategy, MARKETS[market],
            api_key=key, model=model,
        )
    except Exception as error:
        LOG.warning("AI analysis failed (%s)", type(error).__name__)
        await edit_text(pending, "AI analysis is unavailable at the moment.")
        return
    if not result:
        await edit_text(pending, "No AI analysis was returned. Please try again.")
        return
    caption = f"{stock_id} · {label} · AI analysis\n\n{result}"
    for start in range(0, len(caption), 1800):
        chunk = caption[start : start + 1800]
        if start == 0:
            await edit_text(pending, chunk)
        else:
            await message.reply_text(chunk)
    LOG.info("AI analysis delivered")


async def chart_callback(query, app, parts):
    action, symbol, interval, *selection = parts
    symbol, market = parse_symbol(symbol)
    if action == "chart_menu":
        options = [button(label, f"chart:{symbol}:{interval}:{index}") for index, label in enumerate(CHART_RANGES)]
        await query.message.reply_text(
            f"{symbol} · {INTERVALS[interval][0]} · Choose a chart range",
            reply_markup=keyboard(options[:3], options[3:]),
        )
        return
    quote = await quote_for(app, symbol, market, interval)
    if quote is None or "Open" not in quote[0] or quote[0]["Open"].dropna().empty:
        await query.message.reply_text(f"No candle data for {symbol}. Try another interval.")
        return
    async with app.bot_data["chart_lock"]:
        image = await asyncio.to_thread(chart_png, symbol, interval, quote[0], int(selection[0]))
    await query.message.reply_photo(photo=image, filename=f"{symbol}-{interval}.png", caption=f"{symbol} · {INTERVALS[interval][0]}")


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    data = query.data
    if not isinstance(data, str) or not query.message:
        await query.answer()
        return
    parts = data.split(":")
    action = parts[0]
    app, message = context.application, query.message
    chat_id = update.effective_chat.id
    if action == "addfav" and len(parts) == 2:
        symbol, _ = parse_symbol(parts[1])
        changed = change_favorite(chat_id, symbol)
        await query.answer(f"{symbol} added." if changed else f"{symbol} is already in your watchlist.", show_alert=True)
        return

    await query.answer()
    if action in ("tab", "refresh") and len(parts) == 4 and parts[2] in INTERVALS:
        await show_report(message, app, *parts[1:], refresh=action == "refresh")
    elif action == "scan" and len(parts) == 4 and parts[1] in MARKETS and parts[2] in ("overview", "strong", "pullback", "refresh") and parts[3].isdigit():
        if parts[2] == "refresh":
            await edit_text(message, f"⏳ Refreshing {parts[1].upper()} market data…")
        await show_scan(message, app, parts[1], parts[2], int(parts[3]))
    elif data in ("buy_menu", "buy:rescan", "buy:cache:explosive", "buy:cache:pullback", "open_market", "market:rescan"):
        section = {"buy:rescan": "refresh", "market:rescan": "refresh", "buy:cache:explosive": "strong", "buy:cache:pullback": "pullback"}.get(data, "overview")
        if section == "refresh":
            await edit_text(message, "⏳ Refreshing Taiwan market data…")
        await show_scan(message, app, "tw", section)
    elif action in ("open_fav", "fav", "rmfav"):
        page = int(parts[-1]) if len(parts) > 1 and parts[-1].isdigit() else 0
        if action == "rmfav" and len(parts) == 3:
            change_favorite(chat_id, parse_symbol(parts[1])[0], remove=True)
        text, markup = watchlist_view(chat_id, page)
        await edit_text(message, text, reply_markup=markup)
    elif action == "open_point":
        await edit_text(message, SCORING_TEXT, reply_markup=keyboard((HOME,)))
    elif action == "back_main":
        await edit_text(message, MAIN_TEXT, reply_markup=main_keyboard())
    elif action == "chart_menu" and len(parts) == 3 and parts[2] in INTERVALS:
        await chart_callback(query, app, parts)
    elif action == "chart" and len(parts) == 4 and parts[2] in INTERVALS and parts[3] in {"0", "1", "2", "3", "4"}:
        await chart_callback(query, app, parts)
    elif action == "ai" and len(parts) == 3 and parts[2] in INTERVALS:
        await send_ai(message, update, app, *parts[1:])
    elif action == "close_panel":
        with suppress(BadRequest):
            await message.delete()


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    LOG.error("Telegram bot operation failed (%s)", type(context.error).__name__)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text("Something went wrong. Please try again in a moment.")


async def auto_scan(app):
    while True:
        now = datetime.now(analysis.TW_TZ)
        minutes = now.hour * 60 + now.minute
        if now.weekday() < 5 and 9 * 60 <= minutes <= 13 * 60 + 35 and now.minute in (0, 30):
            try:
                await get_scan(app, "tw", refresh=True)
            except Exception as error:
                LOG.warning("Scheduled Taiwan scan failed (%s)", type(error).__name__)
            await asyncio.sleep(61)
        await asyncio.sleep(20)


async def post_init(app):
    db_init()
    app.bot_data["quotes"] = OrderedDict()
    app.bot_data["scan_locks"] = {market: asyncio.Lock() for market in MARKETS}
    app.bot_data["chart_lock"] = asyncio.Lock()
    app.bot_data["ai_lock"] = asyncio.Lock()
    await app.bot.set_my_commands([
        BotCommand("start", "Open the Taiwan and U.S. stock menu"),
        BotCommand("check", "Analyze a stock: /check 2330 or /check NVDA"),
        BotCommand("buy", "Screen a market: /buy tw or /buy us"),
        BotCommand("market", "Market breadth: /market tw or /market us"),
        BotCommand("us", "U.S. market overview and stock radar"),
        BotCommand("fav", "View your Taiwan and U.S. watchlist"),
        BotCommand("add", "Add a ticker: /add 2330 or /add NVDA"),
        BotCommand("remove", "Remove a ticker from the watchlist"),
        BotCommand("point", "View the technical scoring rules"),
        BotCommand("ai", "AI analysis: /ai NVDA or /ai 2330"),
        BotCommand("whoami", "Show your Telegram user ID in a private chat"),
    ])
    app.bot_data["auto_scan_task"] = asyncio.create_task(auto_scan(app))
    print("Telegram commands and SQLite cache initialized.")


async def post_stop(app):
    task = app.bot_data["auto_scan_task"]
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN before starting the bot.")
    app = Application.builder().token(token).concurrent_updates(8).post_init(post_init).post_stop(post_stop).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("check", cmd_check))
    app.add_handler(CommandHandler(["buy", "market", "us"], cmd_market))
    app.add_handler(CommandHandler(["fav", "add", "remove"], cmd_favorite))
    app.add_handler(CommandHandler("point", cmd_point))
    app.add_handler(CommandHandler("ai", cmd_ai))
    app.add_handler(CommandHandler("whoami", cmd_whoami))
    app.add_handler(MessageHandler(filters.ChatType.PRIVATE & filters.Regex(AI_TEXT_COMMAND), cmd_ai_from_text))
    app.add_handler(CallbackQueryHandler(button_callback))
    app.add_error_handler(handle_error)
    try:
        app.run_polling()
    except InvalidToken:
        raise SystemExit("Telegram rejected TELEGRAM_BOT_TOKEN. Verify the token with BotFather.") from None


if __name__ == "__main__":
    main()
