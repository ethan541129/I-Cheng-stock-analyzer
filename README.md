# I-Cheng Stock Bot

I started this project as a Telegram bot for checking Taiwan and U.S. stocks. Later I added a Streamlit dashboard with interactive charts and market scans. Both are written in Python.

## What you can do

### Taiwan stocks

- Look up a stock to see its candlestick chart and 5-, 20-, and 60-period moving averages.
- Check RSI, KD, MACD, ATR, and Bollinger Bands alongside a technical score from -5 to +5.
- See what the analysis suggests for a new entry or an existing position, along with reference prices for stops and targets.
- Run a two-stage scan for strong stocks and bullish pullbacks. Market breadth is the share of stocks trading above their 20-day moving averages.

### U.S. stocks

- Check AAPL, NVDA, MU, TSLA, or another U.S. ticker. The same scoring rules apply to both markets.
- Track major U.S. indexes through SPY, QQQ, DIA, and IWM.
- Look for strong stocks within a selected group of actively traded U.S. names.

### Dashboard and watchlist

- Keep Taiwan and U.S. stocks in one watchlist.
- Set how much price history the dashboard chart shows.

## How the technical score works

The score runs from -5 to +5. It takes into account moving-average trends, RSI momentum, KD crossovers, MACD direction, trading volume, and where the price sits relative to the Bollinger Bands.

The dashboard uses the score to label the setup bullish, neutral, weak, or bearish. It also flags pullbacks that may offer a better entry.

## Optional AI analysis

Enter the password and select **Generate AI analysis**. The dashboard calls the OpenAI API only when you ask for a report, which keeps API usage down.

The report starts with the short-term trend. It covers possible entries, how to handle an open position, and where to watch for support and risk. It then looks at the longer-term trend and any available company fundamentals. The summary gives an overall bullish, neutral, or bearish outlook.

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Matplotlib
- yfinance
- twstock
- SQLite
- python-telegram-bot
- OpenAI API

## Project structure

```text
I-Cheng-stock-analyzer/
├── streamlit_app.py
├── telegram_bot.py
├── stock_analysis.py
├── requirements.txt
├── requirements-telegram.txt
└── README.md
```

`streamlit_app.py` runs the web dashboard, and `telegram_bot.py` runs the Telegram bot. The bot imports its analysis code from `stock_analysis.py`.

## Run the dashboard locally

Install the dashboard dependencies.

```bash
pip install -r requirements.txt
```

Run Streamlit.

```bash
streamlit run streamlit_app.py
```

## Run the Telegram bot

Install the bot dependencies with Python 3.12.

```bash
python -m pip install -r requirements-telegram.txt
```

Set `TELEGRAM_BOT_TOKEN` in the environment where the bot will run. The PowerShell 7 command below hides the BotFather token as you enter it.

```powershell
$env:TELEGRAM_BOT_TOKEN = Read-Host -MaskInput 'BotFather token'
python telegram_bot.py
```

Send `/start` in Telegram to open the menu. Try `/check NVDA` for a stock report, `/buy tw` or `/buy us` to scan a market, and `/fav` to see your watchlist.

### Enable AI in Telegram

1. Open a private chat with the bot and send `/whoami` to get your numeric Telegram user ID.
2. Set `OPENAI_API_KEY` and `TELEGRAM_AI_USER_IDS` in the bot's environment. Separate user IDs with commas if you're granting access to more than one account. To pick a different model, set `OPENAI_MODEL` to a Responses API model your OpenAI project can use. The default is `gpt-6-luna`.
3. Restart the bot, then send `/ai NVDA` or press **AI analysis** on a stock report. Only authorized accounts can request AI analysis, and they need to do it in a private chat with the bot.

Store credentials in your shell environment or your host's secret manager. The bot saves its scan cache and watchlist locally.

## Deploy on Streamlit Community Cloud

1. Upload `streamlit_app.py`, `requirements.txt`, and `README.md` to GitHub.
2. Connect the repository to Streamlit Community Cloud.
3. Set the main file path to `streamlit_app.py`.
4. Deploy the app.

To enable AI on the dashboard, add these settings to Streamlit Secrets, where you can store the API key and password.

```toml
OPENAI_API_KEY = "your-api-key"
AI_ACCESS_PASSWORD = "your-private-password"
OPENAI_MODEL = "gpt-6-luna"
```

## Why I built this

I wanted to build something with real market data. I wrote the scoring rules in Python to turn several technical indicators into one score I could read at a glance. Building the dashboard and the bot made me think about which details belong on a chart and which fit in a Telegram message.

Along the way, I learned to cache market scans, set up password access for AI analysis, and deploy the app.

## Notes

- Yahoo Finance data can be delayed, and some tickers may have gaps.
- The first Taiwan market scan can take longer than subsequent scans.
- This project is for education, research, and portfolio demonstrations only. It does not provide financial advice.
