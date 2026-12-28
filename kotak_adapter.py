from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr


IST = ZoneInfo("Asia/Kolkata")


def _redact_keys(message: str) -> str:
    return re.sub(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        "<redacted>",
        message,
    )


def _check_response(response: dict[str, Any], operation: str) -> None:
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


def _find_ltp(node: Any, instrument_token: str) -> float:
    matches: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            token = item.get("instrument_token", item.get("instrumentToken"))
            if (token is None or str(token) == instrument_token) and "ltp" in item:
                value = _number(item["ltp"])
                if np.isfinite(value) and value > 0:
                    matches.append(value)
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


def kotak_spot(
    client: Any, instrument_token: str, exchange_segment: str = "nse_cm"
) -> float:
    """Read one underlying/index LTP using the Kotak Neo quotes API."""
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
    return _find_ltp(response, str(instrument_token))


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
    spot_fallback: float | None = None,
) -> pd.DataFrame:
    """Fetch Kotak option-chain snapshots and estimate IV/delta from LTP.

    Kotak's option-chain payload supplies LTP/OI/volume but not IV/Greeks.
    The returned IV and delta are Black-Scholes estimates from LTP and the
    supplied underlying quote; bid/ask midpoint pricing is not used here.
    If the quotes endpoint fails (for example, HTTP 424 on script-details/1.0)
    and ``spot_fallback`` is provided, the fallback close price is used instead.
    """
    if count <= 0 or count % 10:
        raise ValueError("count must be a positive multiple of 10.")
    captured_at = timestamp or datetime.now(IST)
    if captured_at.tzinfo is None:
        captured_at = captured_at.replace(tzinfo=IST)
    captured_at = captured_at.astimezone(IST)
    spot_source = "quotes"
    try:
        spot = kotak_spot(client, spot_token, spot_exchange_segment)
    except (RuntimeError, ValueError, TypeError) as quote_error:
        if spot_fallback is not None and np.isfinite(spot_fallback) and spot_fallback > 0:
            print(
                f"Warning: Kotak quotes failed ({quote_error}); "
                f"falling back to latest candle close ({float(spot_fallback):,.2f})."
            )
            spot = float(spot_fallback)
            spot_source = "bar_close_fallback"
        else:
            raise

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
                rows.append(
                    {
                        "timestamp": captured_at,
                        "expiry": expiry,
                        "dte_days": dte,
                        "option_type": "CE" if option_type == "call" else "PE",
                        "strike": strike,
                        "spot": spot,
                        "spot_source": spot_source,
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
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
    combined = combined.dropna(subset=list(keys)).sort_values(list(keys))
    combined = combined.drop_duplicates(list(keys), keep="last")
    combined.to_csv(destination, index=False)
    return combined
