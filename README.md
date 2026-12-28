# Indian Options Volatility Research (Deepnote starter)

This project contains a Kotak Neo data adapter, two analysis pipelines, and a Streamlit dashboard:

1. **VRP + HAR-RV** — session realized variance from intraday closes, a walk-forward HAR-RV forecast, an implied-versus-forecast variance spread, a prior-history z-score/quartile alert, and optional Telegram/Discord notification.
2. **IV skew + term spread** — 25-delta put-minus-call risk reversal and 7-DTE minus 30-DTE ATM IV, with no-lookahead rolling z-scores and unusual-skew flags.
3. **Dashboard** — upload the two CSV inputs and inspect both sets of metrics.

This is a research scaffold, not an order-entry system or a recommendation to trade. The Kotak adapter fetches market data only; it does not place orders. Alert delivery is disabled by default. Do not interpret synthetic test values as market signals.

## Import into Deepnote

1. In Deepnote, create a project and add GitHub repository `bojanselvanambi/Options` on branch `main`.
2. If prompted, install/authorize Deepnote's GitHub App with access limited to this repository.
3. Enable Deepnote Git sync for the connected repository. Deepnote's documentation lists repository import/Git sync as available on Team and Enterprise plans.
4. Install `requirements.txt` in the project environment.
5. Configure Kotak Neo's official `kotakneoapi` SDK credentials and instrument tokens as Deepnote environment variables/secrets; do not put credentials in notebook cells or CSVs.
6. Run `00_kotak_ingest.ipynb` to fetch candles and a chain snapshot. It appends data to `data/`; intraday bars should be collected incrementally because the Kotak historical intraday endpoint has a limited lookback.
7. Run `01_vrp_har_rv.ipynb` and `02_iv_skew_spread.ipynb`.
8. To publish the dashboard, configure a Deepnote App to run `app.py` with the project environment.
9. Configure scheduled ingestion every 15–60 minutes during market sessions, and run the daily VRP notebook after the close. A schedule cannot make static CSVs current.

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

One snapshot should contain multiple strikes and expiries for a single instrument. Kotak's documented option-chain response provides the current last traded price, volume, and open interest, but not historical option-chain snapshots, IV/Greeks, or bid/ask in that response. The adapter derives IV and delta from LTP using Black-Scholes, current underlying spot, time to expiry, and configurable rate/dividend assumptions. This is a noisy proxy; stale LTPs, wide spreads, dividends/carry, and near-expiry prices can distort it. For production use, use synchronized bid/ask snapshots and validate the model assumptions.

## Signal definitions and safeguards

- Daily VRP proxy: `target-tenor ATM IV² - 252 × HAR forecast daily RV`. The HAR forecast is one session ahead; annualization makes it a variance-rate comparison, but this remains a proxy and not a model-free variance risk premium.
- The VRP z-score and 75th percentile use **prior observations only**. `entered_top_quartile` fires on a transition into the upper quartile, not on every day it remains there.
- Skew is 25-delta put IV minus 25-delta call IV. Term spread is short-tenor ATM IV minus long-tenor ATM IV. Positive risk reversal means richer put IV.
- Skew z-scores use prior samples only. The default 260-sample window and 50-sample minimum are research defaults; at 15-minute sampling, 260 samples are about ten full sessions, not a universal calibration.
- Missing target-tenor coverage yields missing metrics rather than extrapolated surface values.

## Kotak Neo adapter

`00_kotak_ingest.ipynb` uses `NeoAPI` from Kotak's `kotakneoapi` Python SDK. Configure these Deepnote secrets/environment variables first:

- `KOTAK_CONSUMER_KEY`
- `KOTAK_UNDERLYING` (for example, `NIFTY`)
- `KOTAK_SPOT_TOKEN` (the Kotak instrument token for the underlying/index quote)
- `KOTAK_OHLCV_NEOSYMBOL` (the Kotak Neo symbol for the underlying/index candle history, including exchange segment)

The adapter requests the nearest expiries to 7 and 30 calendar days for the option surface and derives IV/delta from the chain's LTP. Verify the configured underlying/spot token and carry assumptions before relying on any output. Historical 5-minute candles are only available for a limited lookback per Kotak's endpoint, so they are downloaded for a recent range and appended to build the rolling HAR history over time. Kotak's option-chain endpoint provides current snapshots; historical VRP/skew baselines therefore start accumulating only after ingestion is scheduled. The default HAR setup needs at least 83 valid sessions to forecast, and the rolling VRP threshold needs at least 60 prior VRP observations; expect a warm-up period. API limits, data entitlements, SDK versions, and Kotak's current documentation govern actual availability.

Official references: [Kotak Neo Python SDK](https://github.com/Kotak-Neo/kotak-neo-python), [option-chain API](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/option_chain.md), [historical candles](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/historical_data.md), and [quotes](https://github.com/Kotak-Neo/kotak-neo-python/blob/main/docs/functions/market_data/quotes.md).

## Optional alerts

Set Deepnote environment variables/secrets (never commit credentials):

- `ENABLE_ALERTS=true`
- `ALERT_CHANNEL=telegram` or `discord`
- Telegram: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- Discord: `DISCORD_WEBHOOK_URL`

The daily notebook sends only when `entered_top_quartile` is true. Alerts are off unless explicitly enabled. Validate alert content and test with a non-trading message before scheduling.

## Testing

Run `pytest -q` from this folder. The tests use synthetic data only to verify calculations and do not represent performance.
