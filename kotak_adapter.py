from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import re
import time as _time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr


IST = ZoneInfo("Asia/Kolkata")
NSE_SESSION_OPEN = time(9, 15)
NSE_SESSION_CLOSE = time(15, 30)
INTERVAL_MAX_DAYS: dict[str, int] = {
    "1min": 30,
    "3min": 30,
    "5min": 30,
    "10min": 60,
    "15min": 60,
    "30min": 90,
    "60min": 90,
    "D": 180,
    "W": 180,
}
QUOTE_TIME_KEYS = (
    "lstup_time",
    "lastTradeTime",
    "lastUpdateTime",
    "ltt",
    "lut",
    "updateTime",
    "quoteTime",
)


def is_nse_regular_session(ts: datetime) -> bool:
    """Return True when ``ts`` falls within NSE Mon-Fri 09:15-15:30 IST."""
    ist_ts = ts.replace(tzinfo=IST) if ts.tzinfo is None else ts.astimezone(IST)
    return ist_ts.weekday() < 5 and NSE_SESSION_OPEN <= ist_ts.time() <= NSE_SESSION_CLOSE


def _parse_ist_timestamp(raw: Any) -> datetime | None:
    """Parse an epoch or string quote timestamp into IST; return None if absent/invalid."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=IST) if raw.tzinfo is None else raw.astimezone(IST)
    num = _number(raw)
    if np.isfinite(num) and num > 0:
        # Epoch milliseconds vs epoch seconds.
        seconds = num / 1000.0 if num >= 1e12 else num
        if 9e8 <= seconds <= 4.1e9:
            return datetime.fromtimestamp(seconds, tz=IST)
    text = str(raw).strip()
    if not text:
        return None
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    dt = parsed.to_pydatetime()
    return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)


def _extract_quote_time(item: dict[str, Any]) -> datetime | None:
    for key in QUOTE_TIME_KEYS:
        if key in item:
            ts = _parse_ist_timestamp(item.get(key))
            if ts is not None:
                return ts
    return None


def _redact_keys(message: str) -> str:
    return re.sub(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        "<redacted>",
        message,
    )


def _check_response(response: dict[str, Any] | list[Any], operation: str) -> None:
    if isinstance(response, list):
        for item in response:
            if isinstance(item, dict):
                _check_response(item, operation)
        return
    if not isinstance(response, dict):
        raise TypeError(f"Kotak {operation} returned a non-dictionary response.")
    if str(response.get("status", "")).upper() == "ERROR":
        fault = response.get("fault", {})
        message = fault.get("message", "Unknown Kotak API error") if isinstance(fault, dict) else str(fault)
        raise RuntimeError(f"Kotak {operation} failed: {_redact_keys(str(message))}")
    err = response.get("error")
    if err:
        detail = response.get("message") or (err if isinstance(err, str) else "Unknown Kotak API error")
        raise RuntimeError(f"Kotak {operation} failed: {_redact_keys(str(detail).strip())}")
    code = response.get("code")
    if isinstance(code, int) and not isinstance(code, bool) and code >= 400:
        detail = response.get("message") or f"HTTP {code}"
        raise RuntimeError(f"Kotak {operation} failed (HTTP {code}): {_redact_keys(str(detail).strip())}")


def _number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if np.isfinite(result) else np.nan


def _find_spot_quote(node: Any, instrument_token: str) -> tuple[float, datetime | None]:
    matches: list[tuple[float, datetime | None]] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            token = (
                item.get("instrument_token")
                if item.get("instrument_token") is not None
                else item.get("instrumentToken")
                if item.get("instrumentToken") is not None
                else item.get("exchange_token")
            )
            if (token is None or str(token).strip() == instrument_token.strip()) and "ltp" in item:
                value = _number(item["ltp"])
                if np.isfinite(value) and value > 0:
                    matches.append((value, _extract_quote_time(item)))
            for value in item.values():
                visit(value)
        elif isinstance(item, list):
            for value in item:
                visit(value)

    visit(node)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one Kotak LTP for instrument token {instrument_token}; found {len(matches)}."
        )
    return matches[0]


def _find_ltp(node: Any, instrument_token: str) -> float:
    return _find_spot_quote(node, instrument_token)[0]


def kotak_spot_with_time(
    client: Any, instrument_token: str, exchange_segment: str = "nse_cm"
) -> tuple[float, datetime | None]:
    """Read one underlying/index LTP and its quote timestamp (if supplied)."""
    response = client.quotes(
        instrument_tokens=[
            {
                "instrument_token": str(instrument_token),
                "exchange_segment": exchange_segment,
            }
        ],
        quote_type="all",
    )
    _check_response(response, "quotes")
    return _find_spot_quote(response, str(instrument_token))


def kotak_spot(
    client: Any, instrument_token: str, exchange_segment: str = "nse_cm"
) -> float:
    """Read one underlying/index LTP using the Kotak Neo quotes API."""
    return kotak_spot_with_time(client, instrument_token, exchange_segment)[0]


def _bs_price(
    spot: float,
    strike: float,
    years: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    option_type: str,
) -> float:
    if years <= 0 or volatility <= 0 or spot <= 0 or strike <= 0:
        return np.nan
    root_t = np.sqrt(years)
    d1 = (
        np.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility**2) * years
    ) / (volatility * root_t)
    d2 = d1 - volatility * root_t
    discounted_spot = spot * np.exp(-dividend_yield * years)
    discounted_strike = strike * np.exp(-rate * years)
    if option_type == "call":
        return float(discounted_spot * ndtr(d1) - discounted_strike * ndtr(d2))
    return float(discounted_strike * ndtr(-d2) - discounted_spot * ndtr(-d1))


def _implied_vol_and_delta(
    price: float,
    spot: float,
    strike: float,
    years: float,
    rate: float,
    dividend_yield: float,
    option_type: str,
) -> tuple[float, float]:
    if not all(np.isfinite(v) for v in (price, spot, strike, years)) or years <= 0:
        return np.nan, np.nan
    discounted_spot = spot * np.exp(-dividend_yield * years)
    discounted_strike = strike * np.exp(-rate * years)
    lower = max(
        discounted_spot - discounted_strike
        if option_type == "call"
        else discounted_strike - discounted_spot,
        0.0,
    )
    upper = discounted_spot if option_type == "call" else discounted_strike
    if price < lower or price >= upper:
        return np.nan, np.nan

    def objective(volatility: float) -> float:
        return (
            _bs_price(
                spot,
                strike,
                years,
                rate,
                dividend_yield,
                volatility,
                option_type,
            )
            - price
        )

    try:
        iv = float(brentq(objective, 1e-5, 5.0, maxiter=100))
    except (ValueError, RuntimeError):
        return np.nan, np.nan
    root_t = np.sqrt(years)
    d1 = (
        np.log(spot / strike)
        + (rate - dividend_yield + 0.5 * iv**2) * years
    ) / (iv * root_t)
    call_delta = np.exp(-dividend_yield * years) * ndtr(d1)
    delta = call_delta if option_type == "call" else call_delta - np.exp(-dividend_yield * years)
    return iv, float(delta)


def fetch_kotak_chain_snapshot(
    client: Any,
    underlying: str,
    spot_token: str,
    timestamp: datetime | None = None,
    exchange: str = "nse_fo",
    spot_exchange_segment: str = "nse_cm",
    target_dtes: tuple[int, ...] = (7, 30),
    count: int = 40,
    risk_free_rate: float = 0.06,
    dividend_yield: float = 0.0,
) -> pd.DataFrame:
    """Fetch Kotak option-chain snapshots and estimate IV/delta from LTP.

    Kotak's option-chain payload supplies LTP/OI/volume but not IV/Greeks.
    The returned IV and delta are Black-Scholes estimates from LTP and the
    supplied underlying quote; bid/ask midpoint pricing is not used here.
    """
    if count <= 0 or count % 10:
        raise ValueError("count must be a positive multiple of 10.")
    captured_at = timestamp or datetime.now(IST)
    if captured_at.tzinfo is None:
        captured_at = captured_at.replace(tzinfo=IST)
    captured_at = captured_at.astimezone(IST)
    regular_session = is_nse_regular_session(captured_at)
    spot, spot_quote_time = kotak_spot_with_time(client, spot_token, spot_exchange_segment)
    spot_quote_age = (
        (captured_at - spot_quote_time).total_seconds()
        if spot_quote_time is not None
        else np.nan
    )

    expiries_response = client.expiries(
        exchange=exchange, underlying=underlying, instrument_type="option"
    )
    if isinstance(expiries_response, list):
        expiry_dates = expiries_response
    else:
        _check_response(expiries_response, "expiries")
        expiry_data = expiries_response.get("data")
        if not isinstance(expiry_data, dict):
            expiry_data = expiries_response
        expiry_dates = expiry_data.get("expiries") if isinstance(expiry_data, dict) else None
    if not isinstance(expiry_dates, list) or not expiry_dates:
        raise ValueError("Kotak expiries response did not contain an expiry list.")

    candidates: list[tuple[float, str]] = []
    for raw_expiry in expiry_dates:
        expiry_date = datetime.strptime(str(raw_expiry), "%Y-%m-%d").date()
        expiry_at = datetime.combine(expiry_date, time(15, 30), tzinfo=IST)
        dte = (expiry_at - captured_at).total_seconds() / 86400
        if dte > 0:
            candidates.append((dte, expiry_date.isoformat()))
    if not candidates:
        raise ValueError("Kotak returned no unexpired option expiries.")

    selected_expiries = {
        min(candidates, key=lambda item: (abs(item[0] - target), item[0]))[1]
        for target in target_dtes
    }
    rows = []
    for expiry in sorted(selected_expiries):
        response = client.option_chain(
            exchange=exchange,
            underlying=underlying,
            expiry=expiry,
            instrument_type="option",
            count=count,
        )
        _check_response(response, "option_chain")
        # Live kotakneoapi 3.0.x returns call/put at top level; docs show a "data" wrapper.
        nested_data = response.get("data")
        chain = nested_data if isinstance(nested_data, dict) else response
        if not isinstance(chain, dict):
            raise ValueError(f"Kotak option_chain response for {expiry} has no data object.")
        expiry_date = datetime.strptime(expiry, "%Y-%m-%d").date()
        expiry_at = datetime.combine(expiry_date, time(15, 30), tzinfo=IST)
        dte = (expiry_at - captured_at).total_seconds() / 86400
        years = dte / 365.0
        for side, option_type in (("call", "call"), ("put", "put")):
            contracts = chain.get(side, [])
            if not isinstance(contracts, list):
                raise ValueError(f"Kotak {side} chain for {expiry} is not a list.")
            for contract in contracts:
                # Live kotakneoapi 3.0.x uses inst/strkPrc; docs show instrument/strikePrice.
                instrument = contract.get("instrument") or contract.get("inst") or {}
                quote = contract.get("quote") or {}
                raw_strike = (
                    instrument.get("strikePrice")
                    if instrument.get("strikePrice") is not None
                    else instrument.get("strkPrc")
                )
                strike = _number(raw_strike)
                ltp = _number(quote.get("ltp"))
                if not np.isfinite(strike) or not np.isfinite(ltp) or ltp <= 0:
                    continue
                iv, delta = _implied_vol_and_delta(
                    ltp,
                    spot,
                    strike,
                    years,
                    risk_free_rate,
                    dividend_yield,
                    option_type,
                )
                oi_node = contract.get("openInterest")
                if oi_node is None:
                    oi_node = contract.get("oi")
                oi_value = (
                    _number(oi_node.get("current"))
                    if isinstance(oi_node, dict)
                    else _number(oi_node)
                )
                option_quote_time = _extract_quote_time(quote)
                if option_quote_time is None:
                    option_quote_time = _extract_quote_time(contract)
                option_quote_age = (
                    (captured_at - option_quote_time).total_seconds()
                    if option_quote_time is not None
                    else np.nan
                )
                rows.append(
                    {
                        "timestamp": captured_at,
                        "fetched_at": captured_at,
                        "is_regular_session": regular_session,
                        "spot_quote_time": spot_quote_time,
                        "spot_quote_age_seconds": spot_quote_age,
                        "option_quote_time": option_quote_time,
                        "option_quote_age_seconds": option_quote_age,
                        "expiry": expiry,
                        "dte_days": dte,
                        "option_type": "CE" if option_type == "call" else "PE",
                        "strike": strike,
                        "spot": spot,
                        "iv": iv,
                        "delta": delta,
                        "option_price": ltp,
                        "price_source": "ltp",
                        "volume": _number(quote.get("volume", quote.get("vol"))),
                        "open_interest": oi_value,
                        "symbol": instrument.get("symbol"),
                    }
                )
    if not rows:
        raise ValueError(
            "Kotak returned no usable option prices; check the chain response, "
            "spot token, and market session."
        )
    return pd.DataFrame(rows)


def fetch_kotak_bars(
    client: Any,
    neosymbol: str,
    from_date: str,
    to_date: str,
    interval: str = "5min",
) -> pd.DataFrame:
    """Fetch Kotak historical candles and normalize them to the OHLCV contract."""
    start = date.fromisoformat(from_date)
    end = date.fromisoformat(to_date)
    intraday = interval in {"1min", "3min", "5min"}
    if end < start:
        raise ValueError("to_date must not be earlier than from_date.")
    if intraday and (end - start).days > 30:
        raise ValueError(
            "Kotak intraday history is limited to 30 days per request; "
            "collect and persist bars incrementally."
        )
    response = client.historical_data(
        neosymbol=neosymbol,
        interval=interval,
        from_date=from_date,
        to_date=to_date,
    )
    _check_response(response, "historical_data")
    candles = response.get("data", {}).get("candles", [])
    if not isinstance(candles, list):
        raise ValueError("Kotak historical_data response has no candles list.")
    rows = []
    for candle in candles:
        if not isinstance(candle, (list, tuple)) or len(candle) < 6:
            continue
        rows.append(
            {
                "timestamp": candle[0],
                "open": _number(candle[1]),
                "high": _number(candle[2]),
                "low": _number(candle[3]),
                "close": _number(candle[4]),
                "volume": _number(candle[5]),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Kotak returned no historical candles for the requested range.")
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    result = result.dropna(subset=["timestamp", "close"])
    return result.sort_values("timestamp").drop_duplicates("timestamp", keep="last")


def append_csv(
    path: str | Path,
    rows: pd.DataFrame,
    key: str | tuple[str, ...] = "timestamp",
) -> pd.DataFrame:
    """Append fresh API rows, de-duplicate, and persist a growing local history."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined = rows.copy()
    if destination.exists():
        previous = pd.read_csv(destination)
        combined = pd.concat([previous, combined], ignore_index=True)
    keys = (key,) if isinstance(key, str) else key
    missing = sorted(set(keys) - set(combined.columns))
    if missing:
        raise ValueError(
            f"Cannot persist data without key columns: {', '.join(missing)}."
        )
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce", format="mixed")
    combined = combined.dropna(subset=list(keys)).sort_values(list(keys))
    combined = combined.drop_duplicates(list(keys), keep="last")
    combined.to_csv(destination, index=False)
    return combined


def backfill_kotak_bars(
    client: Any,
    neosymbol: str,
    days: int = 90,
    interval: str = "5min",
    end_date: date | None = None,
    max_empty_chunks: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backfill historical candles backward in Kotak-sized chunks.

    Returns ``(candles_df, chunk_report_df)``. Stops after ``max_empty_chunks``
    consecutive empty chunks so unsupported lookback ranges report cleanly.
    """
    if days <= 0:
        raise ValueError("days must be positive.")
    max_chunk = INTERVAL_MAX_DAYS.get(interval, 30)
    final_date = end_date or datetime.now(IST).date()
    earliest_date = final_date - timedelta(days=days)
    frames: list[pd.DataFrame] = []
    report_rows: list[dict[str, Any]] = []
    cursor_end = final_date
    consecutive_empty = 0

    while cursor_end >= earliest_date:
        cursor_start = max(earliest_date, cursor_end - timedelta(days=max_chunk - 1))
        try:
            chunk = fetch_kotak_bars(
                client,
                neosymbol=neosymbol,
                from_date=cursor_start.isoformat(),
                to_date=cursor_end.isoformat(),
                interval=interval,
            )
            frames.append(chunk)
            report_rows.append(
                {
                    "from_date": cursor_start.isoformat(),
                    "to_date": cursor_end.isoformat(),
                    "status": "ok",
                    "rows": len(chunk),
                }
            )
            consecutive_empty = 0
        except ValueError as err:
            report_rows.append(
                {
                    "from_date": cursor_start.isoformat(),
                    "to_date": cursor_end.isoformat(),
                    "status": "empty",
                    "rows": 0,
                    "detail": str(err),
                }
            )
            consecutive_empty += 1
            if consecutive_empty >= max_empty_chunks:
                break
        cursor_end = cursor_start - timedelta(days=1)

    report = pd.DataFrame(report_rows)
    if not frames:
        raise ValueError(
            f"Kotak returned no {interval} candles across {earliest_date}..{final_date}."
        )
    combined = pd.concat(frames, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce", format="mixed")
    combined = combined.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
    combined = combined.drop_duplicates("timestamp", keep="last")
    return combined, report


def capture_chain_loop(
    client: Any,
    underlying: str,
    spot_token: str,
    out_path: str | Path,
    interval_minutes: int = 5,
    max_captures: int = 1,
    only_regular_session: bool = True,
    sleep_fn: Any = _time.sleep,
    now_fn: Any = None,
    **snapshot_kwargs: Any,
) -> tuple[pd.DataFrame | None, list[dict[str, Any]]]:
    """Capture option-chain snapshots every ``interval_minutes`` during NSE hours."""
    if interval_minutes <= 0 or max_captures <= 0:
        raise ValueError("interval_minutes and max_captures must be positive.")
    clock = now_fn or (lambda: datetime.now(IST))
    log: list[dict[str, Any]] = []
    saved: pd.DataFrame | None = None
    destination = Path(out_path)

    for attempt in range(max_captures):
        now_ts = clock()
        if now_ts.tzinfo is None:
            now_ts = now_ts.replace(tzinfo=IST)
        now_ts = now_ts.astimezone(IST)
        if only_regular_session and not is_nse_regular_session(now_ts):
            log.append(
                {
                    "fetched_at": now_ts,
                    "status": "skipped_outside_regular_session",
                    "rows": 0,
                }
            )
            if max_captures == 1:
                break
        else:
            snap = fetch_kotak_chain_snapshot(
                client,
                underlying=underlying,
                spot_token=spot_token,
                timestamp=now_ts,
                **snapshot_kwargs,
            )
            saved = append_csv(
                destination,
                snap,
                key=("timestamp", "expiry", "option_type", "strike"),
            )
            log.append(
                {
                    "fetched_at": now_ts,
                    "status": "captured",
                    "rows": len(snap),
                }
            )
        if attempt + 1 < max_captures:
            sleep_fn(interval_minutes * 60)

    if saved is None and destination.exists():
        saved = pd.read_csv(destination)
    return saved, log


def _coerce_series_ist(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if pd.api.types.is_datetime64_any_dtype(parsed):
        if getattr(parsed.dt, "tz", None) is None:
            return parsed.dt.tz_localize(IST)
        return parsed.dt.tz_convert(IST)
    converted = series.map(_parse_ist_timestamp)
    return pd.to_datetime(converted, errors="coerce", utc=True).dt.tz_convert(IST)


def _expected_session_slots(session_day: date, interval_minutes: int) -> pd.DatetimeIndex:
    start = datetime.combine(session_day, NSE_SESSION_OPEN, tzinfo=IST)
    # Last bar/capture slot of NSE regular session starts 1 interval before 15:30 IST.
    end = datetime.combine(session_day, NSE_SESSION_CLOSE, tzinfo=IST) - timedelta(
        minutes=interval_minutes
    )
    return pd.date_range(start, end, freq=f"{interval_minutes}min")


def audit_data_quality(
    ohlcv: pd.DataFrame | None,
    option_chain: pd.DataFrame | None,
    bar_interval_minutes: int = 5,
    capture_interval_minutes: int = 5,
    stale_threshold_seconds: int = 300,
) -> dict[str, Any]:
    """Audit missing bars, missing chain captures, off-hours snapshots, and stale quotes."""
    session_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []
    bar_dates: set[date] = set()
    chain_dates: set[date] = set()
    off_hours_bars = 0
    off_hours_snapshots = 0

    bars_by_day: dict[date, set[pd.Timestamp]] = {}
    if ohlcv is not None and not ohlcv.empty and "timestamp" in ohlcv.columns:
        bar_ts = _coerce_series_ist(ohlcv["timestamp"]).dropna()
        for ts in bar_ts:
            dt = ts.to_pydatetime()
            if is_nse_regular_session(dt):
                day = dt.date()
                bar_dates.add(day)
                slot = ts.floor(f"{bar_interval_minutes}min")
                bars_by_day.setdefault(day, set()).add(slot)
            else:
                off_hours_bars += 1

    chains_by_day: dict[date, set[pd.Timestamp]] = {}
    if option_chain is not None and not option_chain.empty and "timestamp" in option_chain.columns:
        work = option_chain.copy()
        ts_col = "fetched_at" if "fetched_at" in work.columns else "timestamp"
        work["_fetch_ts"] = _coerce_series_ist(work[ts_col])
        work = work.dropna(subset=["_fetch_ts"])
        for fetch_ts, group in work.groupby("_fetch_ts", sort=True):
            dt = fetch_ts.to_pydatetime()
            regular = is_nse_regular_session(dt)
            if regular:
                chain_dates.add(dt.date())
                slot = fetch_ts.floor(f"{capture_interval_minutes}min")
                chains_by_day.setdefault(dt.date(), set()).add(slot)
            else:
                off_hours_snapshots += 1

            opt_ages = (
                pd.to_numeric(group["option_quote_age_seconds"], errors="coerce")
                if "option_quote_age_seconds" in group.columns
                else pd.Series(np.nan, index=group.index)
            )
            spot_ages = (
                pd.to_numeric(group["spot_quote_age_seconds"], errors="coerce")
                if "spot_quote_age_seconds" in group.columns
                else pd.Series(np.nan, index=group.index)
            )
            missing_opt_time = int(opt_ages.isna().sum())
            stale_opt = int((opt_ages > stale_threshold_seconds).sum())
            spot_age_val = float(spot_ages.dropna().iloc[0]) if spot_ages.notna().any() else np.nan
            snapshot_rows.append(
                {
                    "fetched_at": fetch_ts,
                    "is_regular_session": regular,
                    "option_rows": int(len(group)),
                    "stale_option_rows": stale_opt,
                    "missing_option_quote_time_rows": missing_opt_time,
                    "max_option_quote_age_s": float(opt_ages.max()) if opt_ages.notna().any() else np.nan,
                    "spot_quote_age_s": spot_age_val,
                    "spot_quote_stale": bool(spot_age_val > stale_threshold_seconds) if np.isfinite(spot_age_val) else None,
                    "spot_quote_time_missing": not np.isfinite(spot_age_val),
                }
            )

    all_dates = sorted(bar_dates | chain_dates)
    for day in all_dates:
        expected_bars = len(_expected_session_slots(day, bar_interval_minutes))
        expected_caps = len(_expected_session_slots(day, capture_interval_minutes))
        got_bars = len(bars_by_day.get(day, set()))
        got_caps = len(chains_by_day.get(day, set()))
        session_rows.append(
            {
                "date": pd.Timestamp(day),
                "expected_bars": expected_bars,
                "captured_bars": got_bars,
                "missing_bars": max(expected_bars - got_bars, 0),
                "expected_chain_captures": expected_caps,
                "captured_chain_slots": got_caps,
                "missing_chain_captures": max(expected_caps - got_caps, 0),
            }
        )

    by_session = pd.DataFrame(session_rows)
    by_snapshot = pd.DataFrame(snapshot_rows)
    summary = {
        "sessions_audited": len(all_dates),
        "total_missing_bars": int(by_session["missing_bars"].sum()) if not by_session.empty else 0,
        "off_hours_bars": int(off_hours_bars),
        "total_snapshots": int(len(by_snapshot)),
        "off_hours_snapshots": int(off_hours_snapshots),
        "total_missing_chain_captures": int(by_session["missing_chain_captures"].sum()) if not by_session.empty else 0,
        "stale_option_rows": int(by_snapshot["stale_option_rows"].sum()) if not by_snapshot.empty else 0,
        "missing_option_quote_time_rows": int(by_snapshot["missing_option_quote_time_rows"].sum()) if not by_snapshot.empty else 0,
        "stale_spot_snapshots": int(sum(1 for x in by_snapshot["spot_quote_stale"] if x is True)) if not by_snapshot.empty else 0,
        "missing_spot_quote_time_snapshots": int(by_snapshot["spot_quote_time_missing"].sum()) if not by_snapshot.empty else 0,
        "stale_threshold_seconds": int(stale_threshold_seconds),
    }
    return {"summary": summary, "by_session": by_session, "by_snapshot": by_snapshot}
