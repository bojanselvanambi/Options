# Indian Options Volatility Research — Live Kotak Neo

Live market-data ingestion and volatility analytics powered exclusively by the official Kotak Neo Python SDK (`kotakneoapi`). Works in **Deepnote**, **Google Colab**, and **local Jupyter Notebook**.

1. **Live Kotak Neo ingestion** — fetches 5-min underlying candles and option-chain snapshots (deriving IV and delta from LTP via Black-Scholes) and persists deduplicated CSV history in `data/`.
2. **VRP + HAR-RV** — session realized variance from intraday closes, walk-forward HAR-RV forecast, implied-versus-forecast variance spread, prior-history z-score/quartile alert, and optional Telegram/Discord notification.
3. **IV skew + term spread** — 25-delta put-minus-call risk reversal, 7-DTE minus 30-DTE ATM IV spread, rolling no-lookahead z-scores, and latest live IV smile.
4. **Dashboard** — Streamlit app (`app.py`) reading the accumulated CSVs.

This is a research scaffold, not an order-entry system or a recommendation to trade. The Kotak adapter fetches market data only; it does not place orders. Alert delivery is disabled by default.

## Notebooks

| Notebook | Purpose | Open in Colab |
| --- | --- | --- |
| **`options_volatility_all_in_one.ipynb`** | **Single self-contained live Kotak Neo notebook** (embeds `quant.py`, `kotak_adapter.py`, `notifications.py` — no `git clone` needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bojanselvanambi/Options/blob/main/options_volatility_all_in_one.ipynb) |
| `00_kotak_ingest.ipynb` | Fetch 5-min candles and live option-chain snapshots from Kotak Neo and append CSVs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bojanselvanambi/Options/blob/main/00_kotak_ingest.ipynb) |
| `01_vrp_har_rv.ipynb` | Daily VRP + HAR-RV monitor with optional upper-quartile alerts | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bojanselvanambi/Options/blob/main/01_vrp_har_rv.ipynb) |
| `02_iv_skew_spread.ipynb` | 25-delta risk reversal and 7D-minus-30D ATM IV term-spread monitor | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bojanselvanambi/Options/blob/main/02_iv_skew_spread.ipynb) |

## Step 1: Get your Kotak Neo API credentials

1. Log in to the **Kotak Neo** mobile app or web portal.
2. Open **More / Menu → Invest → Trade API** (API Dashboard).
3. Click **Create New Application** and copy your **Consumer Key / API Access Token**.
   - Market-data endpoints (`quotes`, `expiries`, `option_chain`, `historical_data`) only require `KOTAK_CONSUMER_KEY` — no 2FA TOTP/MPIN session is needed.
4. Collect these 4 values:
   - `KOTAK_CONSUMER_KEY` — your Consumer Key / API Access Token from Trade API.
   - `KOTAK_UNDERLYING` — e.g. `NIFTY`.
   - `KOTAK_SPOT_TOKEN` — literal index name on `nse_cm` (e.g. `Nifty 50`, `Nifty Bank`) or numeric token for equities.
   - `KOTAK_OHLCV_NEOSYMBOL` — `{exchange_segment}|{instrument_token}` for `historical_data()` (e.g. `nse_cm|Nifty 50`; verify against Kotak's scrip master if `historical_data` returns empty).
5. Optionally set `RISK_FREE_RATE` (default `0.06`), `DIVIDEND_YIELD` (default `0.00`), and `KOTAK_ENVIRONMENT` (default `prod`).

Never paste credentials into notebook code cells, screenshots, or committed files.

## Step 2: Connect credentials & run

### Option A — Deepnote (recommended for scheduled runs + Streamlit dashboard)

1. Create a Deepnote project and connect GitHub repository `bojanselvanambi/Options` on branch `main` (enable Git sync if available on your plan).
2. Deepnote installs dependencies from `requirements.txt`.
3. Open **Integrations → Environment variables** (or project environment settings) and add `KOTAK_CONSUMER_KEY`, `KOTAK_UNDERLYING`, `KOTAK_SPOT_TOKEN`, and `KOTAK_OHLCV_NEOSYMBOL` (plus optional alert variables).
4. Run `options_volatility_all_in_one.ipynb` (single file) **or** schedule:
   - `00_kotak_ingest.ipynb` during NSE hours (`09:15–15:30 IST`, Mon–Fri). Note: Deepnote's Team plan supports hourly/custom cron scheduling; sub-hourly (15–30 min) schedules require Enterprise.
   - `01_vrp_har_rv.ipynb` once daily after market close (~`16:00 IST`).
   - `02_iv_skew_spread.ipynb` alongside ingestion if you want saved notebook outputs.
5. Publish the dashboard: open `app.py` in Deepnote's **Files** panel and click **Create Streamlit app**.

### Option B — Google Colab

1. Click any **Open In Colab** badge above.
2. Open **Secrets** (key icon in the left sidebar), add the 4 `KOTAK_*` variables, and toggle **Notebook access ON** for each.
3. Keep `USE_GOOGLE_DRIVE = True` so CSVs persist at `/content/drive/MyDrive/options_quant_data` across runtime resets.
4. Run the notebook during market sessions to accumulate candles and option-chain snapshots (free Colab has no built-in cron scheduler).

### Option C — Local Jupyter Notebook

Requires Python 3.11+ (3.12 recommended).

```bash
git clone https://github.com/bojanselvanambi/Options.git
cd Options
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in Kotak Neo values (never commit .env)
jupyter notebook
```

## Input data contract

### `data/intraday_ohlcv.csv`

Required: `timestamp`, `close`. One row per intraday bar; timestamps must be consistent and `close` must be positive. Use a consistent bar interval and exchange session convention. Realized variance is the sum of squared within-session log close returns; the first bar return of each session is omitted.

Optional columns such as `open`, `high`, `low`, and `volume` are retained but not used by the current RV estimator.

### `data/option_chain.csv`

Required: `timestamp`, `expiry`, `dte_days`, `option_type`, `strike`, `spot`, `iv`, `delta`.

- `option_type`: `CE`/`PE` or `CALL`/`PUT`.
- `iv`: annualized implied volatility as a decimal (for example, `0.20` means 20%), not `20`.
- `delta`: signed Black-Scholes-style delta (puts negative, calls positive); absolute delta is used to select 25-delta options.
- `dte_days`: nonnegative calendar days to expiry at the snapshot timestamp, supplied by the data adapter.
- Use consistent timestamps/time zone, retain bid/ask if available, and exclude stale/invalid quotes in the adapter. Quotes/IVs are not independently validated for market quality here.

Kotak's documented option-chain response provides LTP, volume, and open interest, but not historical option-chain snapshots, IV/Greeks, or bid/ask in that response. The adapter derives IV and delta from LTP using Black-Scholes, current underlying spot, time to expiry, and configurable rate/dividend assumptions. This is a noisy proxy; stale LTPs, wide spreads, dividends/carry, and near-expiry prices can distort it.

## Signal definitions and safeguards

- Daily VRP proxy: `target-tenor ATM IV² - 252 × HAR forecast daily RV`. The HAR forecast is one session ahead; annualization makes it a variance-rate comparison, but this remains a proxy and not a model-free variance risk premium.
- The VRP z-score and 75th percentile use **prior observations only**. `entered_top_quartile` fires on a transition into the upper quartile, not on every day it remains there.
- Skew is 25-delta put IV minus 25-delta call IV. Term spread is short-tenor ATM IV minus long-tenor ATM IV. Positive risk reversal means richer put IV.
- Skew z-scores use prior samples only. The default 260-sample window and 50-sample minimum are research defaults; at 15-minute sampling, 260 samples are about ten full sessions, not a universal calibration.
- Missing target-tenor coverage yields missing metrics rather than extrapolated surface values.
- Warm-up: HAR-RV needs at least **83 valid sessions**, VRP z-score needs **60 prior VRP observations**, and skew z-scores need **50 snapshots**.

Official Kotak references: [Kotak Neo Python SDK](https://github.com/Kotak-Neo/kotak-neo-python), [option-chain API](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/option_chain.md), [historical candles](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/historical_data.md), and [quotes](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/quotes.md).

## Optional alerts

Set environment variables (Deepnote Environment Variables, Colab Secrets, or local `.env` — never commit credentials):

- `ENABLE_ALERTS=true`
- `ALERT_CHANNEL=telegram` or `discord`
- Telegram: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- Discord: `DISCORD_WEBHOOK_URL`

Alerts are disabled unless explicitly enabled (and in `options_volatility_all_in_one.ipynb`, `SEND_LIVE_ALERTS = True` is also required).
