# Indian Options Volatility Research — Live Kotak Neo

A single self-contained live market-data, matched-horizon volatility forecasting, scoreboard, and point-in-time replay notebook powered by the official Kotak Neo Python SDK (`kotakneoapi`), plus its underlying modules and unit tests. Works in **Google Colab**, **Deepnote**, and **local Jupyter Notebook**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bojanselvanambi/Options/blob/main/options_volatility_all_in_one.ipynb)

This is a research scaffold, not an order-entry system or a recommendation to trade. The Kotak adapter fetches market data only; it does not place orders. Alert delivery is disabled by default.

## Core capabilities

1. **Trusted history & data quality audit** — backfills `5min` historical candles in Kotak-sized (`≤ 30`-day) chunks, captures option chains on a 5-minute regular-session cadence (`09:15–15:30 IST`, Mon–Fri), records `fetched_at`, `spot_quote_time`, and `option_quote_time` separately where Kotak provides them, and charts missing captures, off-hours snapshots, stale quotes, and unknown-age quotes.
2. **Matched 7-calendar-day variance forecast** — forecasts total variance (overnight + intraday) through the exact same 7-day window as the 7-DTE option using strictly completed past windows (`window_end <= forecast_date`), compared directly against 7-DTE implied total variance and a "repeat last week" baseline.
3. **Immutable scoreboard (`data/forecast_ledger.csv`)** — locks each live forecast *before* its 7-day outcome window ends (refuses post-outcome `live_locked` writes and never overwrites an existing locked row), then scores HAR-RV and "repeat last week" on **identical matured dates** with MAE, RMSE, bias, QLIKE, vol-pt MAE, win rate, and signed-error charts.
4. **Replayable NIFTY report** — pick any past close via `REPLAY_DATE` to inspect strictly what the notebook knew then vs what actually happened over the following 7 calendar days (including daily overnight vs intraday variance breakdown).

## Repository layout

- `options_volatility_all_in_one.ipynb` — single self-contained notebook (embeds `quant.py`, `kotak_adapter.py`, and `notifications.py`; no `git clone` needed)
- `quant.py` — session variance (overnight + intraday), matched-horizon HAR-RV & repeat-last-week forecasts, forecast ledger/scoreboard, replay report, VRP, 25-delta risk reversal, and ATM term spread
- `kotak_adapter.py` — Kotak Neo market-data client, quote-time capture, candle backfill, regular-session chain capture loop, data-quality audit, Black-Scholes LTP → IV/delta solver, and deduplicating CSV appender
- `notifications.py` — optional Telegram/Discord webhook sender (disabled by default)
- `tests/test_quant.py` — unit tests for `quant.py` and `kotak_adapter.py`
- `requirements.txt` — Python dependencies
- `.env.example` — environment-variable template (copy to `.env` for local runs; never commit `.env`)
- `data/.gitkeep` — placeholder directory for local CSV history and `forecast_ledger.csv` (`data/*.csv` is gitignored)

## Step 1: Get your Kotak Neo credentials

1. Log in to the **Kotak Neo** mobile app or web portal.
2. Open **More / Menu → Invest → Trade API** (API Dashboard).
3. Copy your **Consumer Key / API Access Token** from your active application.
4. Set these 4 environment variables:
   - `KOTAK_CONSUMER_KEY` — Consumer Key / API Access Token from Trade API.
   - `KOTAK_UNDERLYING` — e.g. `NIFTY`.
   - `KOTAK_SPOT_TOKEN` — literal index name on `nse_cm` (e.g. `Nifty 50`) or numeric token for equities.
   - `KOTAK_OHLCV_NEOSYMBOL` — `{exchange_segment}|{instrument_token}` for `historical_data()` (e.g. `nse_cm|Nifty 50`).

Optional variables: `KOTAK_ENVIRONMENT` (default `prod`), `RISK_FREE_RATE` (default `0.06`), `DIVIDEND_YIELD` (default `0.00`).

Never paste credentials into notebook code cells or commit them to GitHub.

## Step 2: Run the notebook

- **Google Colab:** Click the **Open In Colab** badge above, add the 4 `KOTAK_*` variables under **Secrets** (key icon, toggle **Notebook access ON**), keep `USE_GOOGLE_DRIVE = True` so CSVs and `forecast_ledger.csv` persist at `/content/drive/MyDrive/options_quant_data`, and click **`Runtime` → `Run all`**.
- **Deepnote:** Connect `bojanselvanambi/Options` (`main`), add the 4 `KOTAK_*` variables in **Integrations → Environment variables**, and run `options_volatility_all_in_one.ipynb`. (Deepnote Team supports hourly/custom cron schedules; sub-hourly 15–30 min schedules require Enterprise.)
- **Local Jupyter (Python 3.11+, 3.12 recommended):**
  ```bash
  git clone https://github.com/bojanselvanambi/Options.git
  cd Options
  python -m venv .venv
  # Windows (PowerShell): .\.venv\Scripts\Activate.ps1
  # macOS / Linux:        source .venv/bin/activate
  pip install -r requirements.txt
  cp .env.example .env   # fill in Kotak Neo values
  jupyter notebook
  ```

## Data contract & safeguards

- `data/intraday_ohlcv.csv`: requires `timestamp`, `close` (positive); `open` is used for overnight returns when present.
- `data/option_chain.csv`: requires `timestamp`, `expiry`, `dte_days`, `option_type` (`CE`/`PE`/`CALL`/`PUT`), `strike`, `spot`, `iv` (decimal), `delta` (signed). New captures also record `fetched_at`, `is_regular_session`, `spot_quote_time`, `spot_quote_age_seconds`, `option_quote_time`, and `option_quote_age_seconds`.
- Live `quotes()` is strictly required for spot pricing — a candle close is never substituted for a failed spot quote.
- `data/forecast_ledger.csv`: stores immutable pre-outcome forecasts (`mode="live_locked"`); entries cannot be locked after `window_end` or overwritten once saved.
- NSE regular session reference: [NSE market timings](https://www.nseindia.in/static/market-data/market-timings) (`09:15–15:30 IST`, Mon–Fri).

## Optional alerts

Set `ENABLE_ALERTS=true`, `ALERT_CHANNEL` (`telegram` or `discord`), plus `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` or `DISCORD_WEBHOOK_URL` as secrets/env vars, and set `SEND_LIVE_ALERTS = True` in the notebook's configuration cell. Alerts are off by default.

## Testing

Run `pytest -q` from this folder.

Official Kotak references: [Kotak Neo Python SDK](https://github.com/Kotak-Neo/kotak-neo-python), [option-chain API](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/option_chain.md), [historical candles](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/historical_data.md), and [quotes](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/quotes.md).
