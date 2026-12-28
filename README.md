# Indian Options Volatility Research — Live Kotak Neo

A single self-contained live market-data and volatility research notebook powered by the official Kotak Neo Python SDK (`kotakneoapi`), plus its underlying modules and tests. Works in **Google Colab**, **Deepnote**, and **local Jupyter Notebook**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bojanselvanambi/Options/blob/main/options_volatility_all_in_one.ipynb)

This is a research scaffold, not an order-entry system or a recommendation to trade. The Kotak adapter fetches market data only; it does not place orders. Alert delivery is disabled by default.

## Repository layout

- `options_volatility_all_in_one.ipynb` — single self-contained notebook (embeds `quant.py`, `kotak_adapter.py`, and `notifications.py`; no `git clone` needed)
- `quant.py` — realized variance, walk-forward HAR-RV, VRP proxy, 25-delta risk reversal, and ATM term spread calculations
- `kotak_adapter.py` — Kotak Neo market-data client, Black-Scholes LTP → IV/delta solver, and deduplicating CSV appender
- `notifications.py` — optional Telegram/Discord webhook sender (disabled by default)
- `tests/test_quant.py` — unit tests for `quant.py` and `kotak_adapter.py`
- `requirements.txt` — Python dependencies
- `.env.example` — environment-variable template (copy to `.env` for local runs; never commit `.env`)
- `data/.gitkeep` — placeholder directory for local CSV history (`data/*.csv` is gitignored)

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

- **Google Colab:** Click the **Open In Colab** badge above, add the 4 `KOTAK_*` variables under **Secrets** (key icon, toggle **Notebook access ON**), keep `USE_GOOGLE_DRIVE = True` so CSVs persist at `/content/drive/MyDrive/options_quant_data`, and click **`Runtime` → `Run all`**.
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

## Data contract & warm-up

- `data/intraday_ohlcv.csv`: requires `timestamp`, `close` (positive). Realized variance sums squared within-session log close returns (first bar return omitted).
- `data/option_chain.csv`: requires `timestamp`, `expiry`, `dte_days`, `option_type` (`CE`/`PE`/`CALL`/`PUT`), `strike`, `spot`, `iv` (decimal, e.g. `0.20`), `delta` (signed).
- Kotak's option-chain endpoint provides LTP/OI/volume rather than IV/Greeks or bid/ask; `kotak_adapter.py` derives IV and delta from LTP and the live `quotes()` spot price (failing fast if `quotes()` fails — it does not substitute a candle close).
- Warm-up requirements: HAR-RV needs **≥ 83 valid sessions**, VRP z-score needs **60 prior VRP observations**, and skew z-scores need **50 snapshots**.

## Optional alerts

Set `ENABLE_ALERTS=true`, `ALERT_CHANNEL` (`telegram` or `discord`), plus `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` or `DISCORD_WEBHOOK_URL` as secrets/env vars, and set `SEND_LIVE_ALERTS = True` in the notebook's configuration cell. Alerts are off by default.

## Testing

Run `pytest -q` from this folder.

Official Kotak references: [Kotak Neo Python SDK](https://github.com/Kotak-Neo/kotak-neo-python), [option-chain API](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/option_chain.md), [historical candles](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/historical_data.md), and [quotes](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/quotes.md).
