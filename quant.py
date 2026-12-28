from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


IST = ZoneInfo("Asia/Kolkata")
TRADING_DAYS = 252
OPTION_TYPES = {"CE": "call", "PE": "put", "CALL": "call", "PUT": "put"}


@dataclass(frozen=True)
class DataContract:
    """Required columns for the two CSV inputs."""

    ohlcv: tuple[str, ...] = ("timestamp", "close")
    options: tuple[str, ...] = (
        "timestamp",
        "expiry",
        "dte_days",
        "option_type",
        "strike",
        "spot",
        "iv",
        "delta",
    )


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def prepare_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize intraday bars and calculate session realized variance."""
    _require_columns(frame, DataContract().ohlcv, "OHLCV data")
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
    data = data.loc[data["close"] > 0].copy()
    if data.empty:
        raise ValueError("OHLCV data has no valid positive closes.")

    data["session"] = data["timestamp"].dt.date
    data["log_return"] = np.log(data["close"]).groupby(data["session"]).diff()
    realized = (
        data.groupby("session")["log_return"]
        .apply(lambda returns: float(np.square(returns.dropna()).sum()))
        .rename("realized_variance")
        .to_frame()
    )
    realized.index = pd.to_datetime(realized.index)
    realized.index.name = "date"
    return realized.loc[realized["realized_variance"] > 0]


def har_forecast(
    realized_variance: pd.Series,
    min_train: int = 60,
    train_window: int = 504,
) -> pd.DataFrame:
    """Walk-forward HAR-RV one-session forecast, using only earlier observations."""
    rv = pd.to_numeric(realized_variance, errors="coerce").dropna().sort_index()
    rv = rv.loc[rv > 0].astype(float)
    if rv.empty:
        raise ValueError("HAR-RV requires positive realized-variance observations.")

    log_rv = np.log(rv)
    features = pd.DataFrame(index=rv.index)
    features["daily"] = log_rv.shift(1)
    features["weekly"] = np.log(rv.shift(1).rolling(5, min_periods=5).mean())
    features["monthly"] = np.log(rv.shift(1).rolling(22, min_periods=22).mean())
    design = features.to_numpy(dtype=float)
    target = log_rv.to_numpy(dtype=float)
    forecast = np.full(len(rv), np.nan)

    for current in range(len(rv)):
        history_start = max(0, current - train_window)
        train_rows = np.arange(history_start, current)
        valid = np.isfinite(target[train_rows]) & np.isfinite(design[train_rows]).all(axis=1)
        train_rows = train_rows[valid]
        if len(train_rows) < min_train or not np.isfinite(design[current]).all():
            continue

        x_train = np.column_stack([np.ones(len(train_rows)), design[train_rows]])
        coefficients, *_ = np.linalg.lstsq(x_train, target[train_rows], rcond=None)
        residuals = target[train_rows] - x_train @ coefficients
        x_current = np.r_[1.0, design[current]]
        log_prediction = float(x_current @ coefficients)
        # Lognormal correction reduces the downward bias from forecasting log variance.
        log_prediction += 0.5 * float(np.var(residuals, ddof=1)) if len(residuals) > 1 else 0.0
        forecast[current] = float(np.exp(np.clip(log_prediction, -30, 10)))

    return pd.DataFrame(
        {
            "realized_variance": rv,
            "har_forecast_daily_variance": forecast,
            "har_forecast_annualized_variance": forecast * TRADING_DAYS,
        },
        index=rv.index,
    )


def _normalized_options(frame: pd.DataFrame) -> pd.DataFrame:
    _require_columns(frame, DataContract().options, "Option-chain data")
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", format="mixed")
    data["expiry"] = pd.to_datetime(data["expiry"], errors="coerce", format="mixed")
    for column in ("dte_days", "strike", "spot", "iv", "delta"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["option_type"] = (
        data["option_type"].astype(str).str.strip().str.upper().map(OPTION_TYPES)
    )
    data = data.dropna(
        subset=[
            "timestamp",
            "expiry",
            "dte_days",
            "strike",
            "spot",
            "iv",
            "delta",
            "option_type",
        ]
    )
    # IV is supplied as a decimal (e.g. 0.20 for 20%), not percentage points.
    data = data.loc[(data["iv"] > 0) & (data["iv"] < 5) & (data["dte_days"] >= 0)]
    if data.empty:
        raise ValueError("Option-chain data has no valid rows after normalization.")
    return data


def _atm_by_expiry(snapshot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for expiry, group in snapshot.groupby("expiry", sort=True):
        spot = float(group["spot"].median())
        strikes = group.assign(distance=(group["strike"] - spot).abs())
        nearest_strike = float(strikes.loc[strikes["distance"].idxmin(), "strike"])
        atm = group.loc[group["strike"] == nearest_strike]
        rows.append(
            {
                "expiry": expiry,
                "dte_days": float(atm["dte_days"].median()),
                "atm_iv": float(atm["iv"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("dte_days")


def _iv_at_target(
    expiry_surface: pd.DataFrame, target_dte: float, max_gap: float = 5.0
) -> float:
    surface = expiry_surface.dropna(subset=["dte_days", "atm_iv"]).sort_values("dte_days")
    if surface.empty:
        return np.nan
    lower = surface.loc[surface["dte_days"] <= target_dte].tail(1)
    upper = surface.loc[surface["dte_days"] >= target_dte].head(1)
    if not lower.empty and not upper.empty:
        lo, hi = lower.iloc[0], upper.iloc[0]
        if lo["dte_days"] == hi["dte_days"]:
            return float(lo["atm_iv"])
        weight = (target_dte - lo["dte_days"]) / (hi["dte_days"] - lo["dte_days"])
        # Interpolate total variance, then convert back to annualized IV.
        lo_var = float(lo["atm_iv"]) ** 2 * float(lo["dte_days"]) / 365.0
        hi_var = float(hi["atm_iv"]) ** 2 * float(hi["dte_days"]) / 365.0
        target_var = lo_var + weight * (hi_var - lo_var)
        return float(np.sqrt(max(target_var, 0.0) * 365.0 / target_dte))

    nearest = surface.iloc[(surface["dte_days"] - target_dte).abs().argsort()[:1]].iloc[0]
    if abs(float(nearest["dte_days"]) - target_dte) > max_gap:
        return np.nan
    return float(nearest["atm_iv"])


def _surface_at_targets(
    snapshot: pd.DataFrame, target_dtes: tuple[int, ...]
) -> dict[int, float]:
    expiry_surface = _atm_by_expiry(snapshot)
    return {
        target: _iv_at_target(expiry_surface, target)
        for target in target_dtes
    }


def _prior_rolling_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    prior = series.shift(1)
    mean = prior.rolling(window, min_periods=min_periods).mean()
    std = prior.rolling(window, min_periods=min_periods).std(ddof=1)
    return (series - mean) / std.replace(0, np.nan)


def calculate_vrp(
    ohlcv: pd.DataFrame,
    option_chain: pd.DataFrame,
    target_dte: int = 7,
    lookback: int = 252,
    min_history: int = 60,
) -> pd.DataFrame:
    """Join annualized implied variance to the HAR forecast and form a no-lookahead signal."""
    realized = prepare_ohlcv(ohlcv)
    har = har_forecast(realized["realized_variance"])
    options = _normalized_options(option_chain)

    rows = []
    for timestamp, snapshot in options.groupby("timestamp", sort=True):
        iv = _surface_at_targets(snapshot, (target_dte,))[target_dte]
        rows.append(
            {
                "timestamp": timestamp,
                "date": timestamp.date(),
                "implied_iv": iv,
            }
        )
    implied = pd.DataFrame(rows)
    implied = implied.dropna(subset=["implied_iv"])
    if implied.empty:
        raise ValueError(
            f"No option snapshots could be matched to {target_dte} DTE; "
            "check dte_days coverage or adjust target_dte."
        )
    implied = implied.sort_values("timestamp").drop_duplicates("date", keep="last")
    implied["date"] = pd.to_datetime(implied["date"])
    result = implied.set_index("date").join(har, how="inner")
    result = result.dropna(subset=["har_forecast_annualized_variance"])
    if result.empty:
        raise ValueError(
            "Not enough overlapping history for a HAR-RV forecast. "
            "Collect at least 83 valid sessions of intraday OHLCV and matching option snapshots."
        )
    result["implied_annualized_variance"] = result["implied_iv"] ** 2
    result["vrp"] = (
        result["implied_annualized_variance"]
        - result["har_forecast_annualized_variance"]
    )
    result["vrp_zscore"] = _prior_rolling_zscore(
        result["vrp"], window=lookback, min_periods=min_history
    )
    result["vrp_top_quartile"] = result["vrp"] > result["vrp"].shift(1).rolling(
        lookback, min_periods=min_history
    ).quantile(0.75)
    result["entered_top_quartile"] = result["vrp_top_quartile"] & ~result[
        "vrp_top_quartile"
    ].shift(1, fill_value=False)
    return result


def _delta_iv_by_expiry(snapshot: pd.DataFrame, option_type: str) -> pd.DataFrame:
    target = snapshot.loc[snapshot["option_type"] == option_type].copy()
    rows = []
    for expiry, group in target.groupby("expiry", sort=True):
        # Calls have positive deltas and puts negative deltas in the input contract.
        distance = (group["delta"].abs() - 0.25).abs()
        selected = group.loc[distance.idxmin()]
        rows.append(
            {
                "expiry": expiry,
                "dte_days": float(selected["dte_days"]),
                "iv": float(selected["iv"]),
            }
        )
    return pd.DataFrame(rows)


def calculate_skew_spread(
    option_chain: pd.DataFrame,
    skew_target_dte: int = 30,
    short_target_dte: int = 7,
    long_target_dte: int = 30,
    lookback: int = 260,
    min_history: int = 50,
) -> pd.DataFrame:
    """Calculate 25-delta put-call risk reversal and short/long ATM IV term spread."""
    options = _normalized_options(option_chain)
    rows = []
    for timestamp, snapshot in options.groupby("timestamp", sort=True):
        put_surface = _delta_iv_by_expiry(snapshot, "put")
        call_surface = _delta_iv_by_expiry(snapshot, "call")
        put_iv = _iv_at_target(
            put_surface.rename(columns={"iv": "atm_iv"}), skew_target_dte
        )
        call_iv = _iv_at_target(
            call_surface.rename(columns={"iv": "atm_iv"}), skew_target_dte
        )
        atm_ivs = _surface_at_targets(
            snapshot, (short_target_dte, long_target_dte)
        )
        rows.append(
            {
                "timestamp": timestamp,
                "put25_iv": put_iv,
                "call25_iv": call_iv,
                "risk_reversal_25d": put_iv - call_iv,
                "atm_iv_short": atm_ivs[short_target_dte],
                "atm_iv_long": atm_ivs[long_target_dte],
                "term_spread": atm_ivs[short_target_dte]
                - atm_ivs[long_target_dte],
            }
        )

    result = pd.DataFrame(rows).sort_values("timestamp").set_index("timestamp")
    for metric in ("risk_reversal_25d", "term_spread"):
        result[f"{metric}_zscore"] = _prior_rolling_zscore(
            result[metric], window=lookback, min_periods=min_history
        )
    result["unusual_put_skew"] = result["risk_reversal_25d_zscore"] >= 2.0
    result["unusual_call_skew"] = result["risk_reversal_25d_zscore"] <= -2.0
    result["unusual_term_spread"] = result["term_spread_zscore"].abs() >= 2.0
    return result


def _parse_session_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if pd.api.types.is_datetime64_any_dtype(parsed):
        return parsed.dt.date
    return series.map(
        lambda v: pd.to_datetime(v, errors="coerce").date()
        if pd.notna(pd.to_datetime(v, errors="coerce"))
        else pd.NaT
    )


def _var_to_annual_vol(total_var: Any, horizon_days: int) -> Any:
    return np.sqrt(np.clip(total_var, 0.0, None) * (365.0 / horizon_days))


def prepare_session_variance(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute per-session intraday, overnight, and total variance from bars.

    If an ``open`` column is present and positive for a session's first bar,
    it is used for the overnight return; otherwise the first bar's ``close`` is used.
    """
    _require_columns(frame, DataContract().ohlcv, "OHLCV data")
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", format="mixed")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    has_open = "open" in data.columns
    if has_open:
        data["open"] = pd.to_numeric(data["open"], errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(data["timestamp"]):
        data["timestamp"] = pd.to_datetime(
            data["timestamp"].map(
                lambda v: (
                    v.replace(tzinfo=IST)
                    if isinstance(v, datetime) and v.tzinfo is None
                    else v.astimezone(IST)
                    if isinstance(v, datetime)
                    else pd.NaT
                )
            ),
            errors="coerce",
            utc=True,
        ).dt.tz_convert(IST)
    data = data.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
    data = data.loc[data["close"] > 0].copy()
    if data.empty:
        raise ValueError("OHLCV data has no valid positive closes.")

    data["session"] = _parse_session_dates(data["timestamp"])
    data = data.dropna(subset=["session"])
    rows: list[dict[str, Any]] = []
    prev_close: float | None = None

    for session_day, group in data.groupby("session", sort=True):
        closes = group["close"].to_numpy(dtype=float)
        first_open = float(group["open"].iloc[0]) if has_open else np.nan
        session_open = first_open if np.isfinite(first_open) and first_open > 0 else float(closes[0])
        session_close = float(closes[-1])
        log_rets = np.diff(np.log(closes)) if len(closes) > 1 else np.array([], dtype=float)
        intraday_var = float(np.square(log_rets).sum()) if len(log_rets) > 0 else 0.0
        if prev_close is not None and prev_close > 0:
            overnight_ret = float(np.log(session_open / prev_close))
            overnight_var = float(overnight_ret**2)
            total_var = overnight_var + intraday_var
        else:
            overnight_ret = np.nan
            overnight_var = np.nan
            total_var = np.nan
        rows.append(
            {
                "date": pd.Timestamp(session_day),
                "bar_count": int(len(group)),
                "session_open": session_open,
                "session_close": session_close,
                "overnight_return": overnight_ret,
                "overnight_variance": overnight_var,
                "intraday_variance": intraday_var,
                "realized_variance": intraday_var,
                "total_variance": total_var,
            }
        )
        prev_close = session_close

    result = pd.DataFrame(rows).set_index("date").sort_index()
    result.index.name = "date"
    return result


def compute_forward_horizon_outcomes(
    session_variance: pd.DataFrame, horizon_days: int = 7
) -> pd.DataFrame:
    """Attach matured forward total variance over ``(date, date + horizon_days]``."""
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    sv = session_variance.sort_index().copy()
    max_date = sv.index.max()
    rows: list[dict[str, Any]] = []
    for current_date in sv.index:
        window_end = current_date + pd.Timedelta(days=horizon_days)
        expected_sessions = len(pd.bdate_range(current_date + pd.Timedelta(days=1), window_end))
        matured = bool(max_date >= window_end)
        if matured:
            fwd = sv.loc[(sv.index > current_date) & (sv.index <= window_end)]
            valid_fwd = len(fwd) > 0 and fwd["total_variance"].notna().all()
            if valid_fwd:
                realized_sessions = int(len(fwd))
                realized_ov = float(fwd["overnight_variance"].sum())
                realized_id = float(fwd["intraday_variance"].sum())
                realized_tot = float(fwd["total_variance"].sum())
            else:
                realized_sessions = int(len(fwd))
                realized_ov = np.nan
                realized_id = np.nan
                realized_tot = np.nan
        else:
            realized_sessions = np.nan
            realized_ov = np.nan
            realized_id = np.nan
            realized_tot = np.nan
        rows.append(
            {
                "date": current_date,
                "window_end": window_end,
                "horizon_days": int(horizon_days),
                "expected_horizon_sessions": int(expected_sessions),
                "matured": matured,
                "realized_horizon_sessions": realized_sessions,
                "realized_horizon_overnight_var": realized_ov,
                "realized_horizon_intraday_var": realized_id,
                "realized_horizon_total_var": realized_tot,
            }
        )
    outcomes = pd.DataFrame(rows).set_index("date")
    return sv.join(outcomes)


def forecast_horizon_total_variance(
    session_variance: pd.DataFrame,
    horizon_days: int = 7,
    min_train: int = 30,
    train_window: int = 504,
) -> pd.DataFrame:
    """Walk-forward HAR-RV and naive repeat-last-week forecasts of total variance.

    At close ``d``, forecasts total variance (overnight + intraday) over the
    same ``horizon_days`` calendar window ``(d, d + horizon_days]`` as the option.
    Training uses strictly completed past windows (``window_end <= d``).
    """
    if min_train < 5:
        raise ValueError("min_train must be at least 5.")
    data = compute_forward_horizon_outcomes(session_variance, horizon_days=horizon_days)
    dates = data.index
    tv = data["total_variance"].astype(float)
    positive_tv = tv.where(tv > 0)

    log_tv = np.log(positive_tv)
    features = pd.DataFrame(index=dates)
    features["daily"] = log_tv
    features["weekly"] = np.log(positive_tv.rolling(5, min_periods=5).mean())
    features["monthly"] = np.log(positive_tv.rolling(22, min_periods=22).mean())
    design = features.to_numpy(dtype=float)

    realized_tot = data["realized_horizon_total_var"].to_numpy(dtype=float)
    realized_sess = data["realized_horizon_sessions"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        target_per_session = np.log(realized_tot / realized_sess)
    target_per_session[~np.isfinite(target_per_session)] = np.nan

    expected_sess = data["expected_horizon_sessions"].to_numpy(dtype=float)

    har_total = np.full(len(data), np.nan)
    naive_total = np.full(len(data), np.nan)
    last_week_ov = np.full(len(data), np.nan)
    last_week_id = np.full(len(data), np.nan)
    last_week_tot = np.full(len(data), np.nan)
    last_week_sess = np.full(len(data), np.nan)
    train_used = np.zeros(len(data), dtype=int)

    for current in range(len(data)):
        current_date = dates[current]

        # Repeat-last-week naive forecast using only sessions in (d - horizon_days, d].
        prev_start = current_date - pd.Timedelta(days=horizon_days)
        prev = data.loc[(dates > prev_start) & (dates <= current_date)]
        if len(prev) > 0 and prev["total_variance"].notna().all():
            lw_tot = float(prev["total_variance"].sum())
            lw_ov = float(prev["overnight_variance"].sum())
            lw_id = float(prev["intraday_variance"].sum())
            if lw_tot > 0:
                last_week_ov[current] = lw_ov
                last_week_id[current] = lw_id
                last_week_tot[current] = lw_tot
                last_week_sess[current] = float(len(prev))
                naive_total[current] = (lw_tot / len(prev)) * expected_sess[current]

        if not np.isfinite(design[current]).all():
            continue

        # Training cutoff: past window_end MUST be <= current_date (no lookahead).
        history_start = max(0, current - train_window)
        candidates = np.arange(history_start, current)
        completed = (data["window_end"].iloc[candidates] <= current_date).to_numpy()
        valid = (
            completed
            & np.isfinite(target_per_session[candidates])
            & np.isfinite(design[candidates]).all(axis=1)
        )
        train_rows = candidates[valid]
        train_used[current] = len(train_rows)
        if len(train_rows) < min_train:
            continue

        x_train = np.column_stack([np.ones(len(train_rows)), design[train_rows]])
        coefficients, *_ = np.linalg.lstsq(x_train, target_per_session[train_rows], rcond=None)
        residuals = target_per_session[train_rows] - x_train @ coefficients
        x_current = np.r_[1.0, design[current]]
        log_pred = float(x_current @ coefficients)
        if len(residuals) > 1:
            log_pred += 0.5 * float(np.var(residuals, ddof=1))
        per_session_var = float(np.exp(np.clip(log_pred, -30, 10)))
        har_total[current] = per_session_var * expected_sess[current]

    data["last_week_sessions"] = last_week_sess
    data["last_week_overnight_var"] = last_week_ov
    data["last_week_intraday_var"] = last_week_id
    data["last_week_total_var"] = last_week_tot
    data["train_windows_used"] = train_used
    data["har_forecast_horizon_total_var"] = har_total
    data["naive_forecast_horizon_total_var"] = naive_total
    data["har_forecast_vol"] = _var_to_annual_vol(data["har_forecast_horizon_total_var"], horizon_days)
    data["naive_forecast_vol"] = _var_to_annual_vol(data["naive_forecast_horizon_total_var"], horizon_days)
    data["realized_horizon_vol"] = _var_to_annual_vol(data["realized_horizon_total_var"], horizon_days)
    return data


def _daily_implied_iv(option_chain: pd.DataFrame, target_dte: int) -> pd.DataFrame:
    options = _normalized_options(option_chain)
    rows = []
    for timestamp, snapshot in options.groupby("timestamp", sort=True):
        iv = _surface_at_targets(snapshot, (target_dte,))[target_dte]
        rows.append(
            {
                "timestamp": timestamp,
                "date": timestamp.date(),
                "spot": float(snapshot["spot"].median()),
                "implied_iv": iv,
            }
        )
    implied = pd.DataFrame(rows).dropna(subset=["implied_iv"])
    if implied.empty:
        return pd.DataFrame(columns=["timestamp", "spot", "implied_iv"]).set_index(
            pd.DatetimeIndex([], name="date")
        )
    implied = implied.sort_values("timestamp").drop_duplicates("date", keep="last")
    implied["date"] = pd.to_datetime(implied["date"])
    return implied.set_index("date")


def calculate_matched_vrp(
    ohlcv: pd.DataFrame,
    option_chain: pd.DataFrame,
    horizon_days: int = 7,
    min_train: int = 30,
    train_window: int = 504,
    lookback: int = 252,
    min_history: int = 60,
) -> pd.DataFrame:
    """Compare ``horizon_days``-DTE implied total variance to matched HAR total variance."""
    sv = prepare_session_variance(ohlcv)
    forecasts = forecast_horizon_total_variance(
        sv, horizon_days=horizon_days, min_train=min_train, train_window=train_window
    )
    implied = _daily_implied_iv(option_chain, target_dte=horizon_days)
    joined = forecasts.join(implied[["implied_iv", "spot"]], how="left")
    joined["implied_horizon_total_var"] = (joined["implied_iv"] ** 2) * (horizon_days / 365.0)
    joined["vrp_horizon_total_var"] = (
        joined["implied_horizon_total_var"] - joined["har_forecast_horizon_total_var"]
    )
    joined["vrp_zscore"] = _prior_rolling_zscore(
        joined["vrp_horizon_total_var"], window=lookback, min_periods=min_history
    )
    joined["vrp_top_quartile"] = joined["vrp_horizon_total_var"] > joined[
        "vrp_horizon_total_var"
    ].shift(1).rolling(lookback, min_periods=min_history).quantile(0.75)
    joined["entered_top_quartile"] = joined["vrp_top_quartile"] & ~joined[
        "vrp_top_quartile"
    ].shift(1, fill_value=False)
    return joined


def record_forecast_snapshot(
    ledger_path: str | Path,
    forecast_row: dict[str, Any],
    recorded_at: datetime | None = None,
    mode: str = "live_locked",
) -> pd.DataFrame:
    """Save a forecast before its outcome window closes (immutable once locked)."""
    destination = Path(ledger_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    now_ts = recorded_at or datetime.now(IST)
    now_ts = now_ts.replace(tzinfo=IST) if now_ts.tzinfo is None else now_ts.astimezone(IST)
    recorded_date = pd.Timestamp(now_ts.date())

    forecast_date = pd.Timestamp(forecast_row["forecast_date"]).normalize()
    window_end = pd.Timestamp(forecast_row["window_end"]).normalize()
    if mode == "live_locked" and window_end <= recorded_date:
        raise ValueError(
            f"Cannot save live_locked forecast for {forecast_date.date()} after "
            f"window_end {window_end.date()} has already elapsed."
        )

    entry = {
        "forecast_date": forecast_date.date().isoformat(),
        "window_end": window_end.date().isoformat(),
        "horizon_days": int(forecast_row["horizon_days"]),
        "expected_horizon_sessions": int(forecast_row["expected_horizon_sessions"]),
        "recorded_at_ist": now_ts.isoformat(),
        "mode": mode,
        "har_forecast_horizon_total_var": float(forecast_row["har_forecast_horizon_total_var"]),
        "naive_forecast_horizon_total_var": float(forecast_row["naive_forecast_horizon_total_var"]),
        "implied_iv": float(forecast_row.get("implied_iv", np.nan)),
        "implied_horizon_total_var": float(forecast_row.get("implied_horizon_total_var", np.nan)),
        "vrp_horizon_total_var": float(forecast_row.get("vrp_horizon_total_var", np.nan)),
        "train_windows_used": int(forecast_row.get("train_windows_used", 0)),
    }

    if destination.exists():
        existing = pd.read_csv(destination)
        already_locked = (
            (existing["forecast_date"].astype(str) == entry["forecast_date"])
            & (existing["mode"].astype(str) == "live_locked")
            & (mode == "live_locked")
        ).any()
        if already_locked:
            return existing
        combined = pd.concat([existing, pd.DataFrame([entry])], ignore_index=True)
    else:
        combined = pd.DataFrame([entry])

    combined = combined.sort_values(["forecast_date", "recorded_at_ist"]).reset_index(drop=True)
    combined.to_csv(destination, index=False)
    return combined


def _qlike(realized: pd.Series, forecast: pd.Series) -> pd.Series:
    ratio = realized / forecast.replace(0, np.nan)
    valid = (realized > 0) & (forecast > 0)
    out = pd.Series(np.nan, index=realized.index, dtype=float)
    out.loc[valid] = ratio.loc[valid] - np.log(ratio.loc[valid]) - 1.0
    return out


def score_forecast_ledger(
    ledger: pd.DataFrame,
    session_variance: pd.DataFrame,
    horizon_days: int = 7,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score HAR-RV vs repeat-last-week on exactly the same matured dates."""
    empty_summary = {
        "evaluated_weeks": 0,
        "pending_weeks": 0,
        "har_mae": np.nan,
        "naive_mae": np.nan,
        "har_rmse": np.nan,
        "naive_rmse": np.nan,
        "har_bias": np.nan,
        "naive_bias": np.nan,
        "har_vol_mae": np.nan,
        "naive_vol_mae": np.nan,
        "har_qlike": np.nan,
        "naive_qlike": np.nan,
        "har_win_rate": np.nan,
        "mae_skill_vs_naive": np.nan,
    }
    if ledger is None or ledger.empty:
        return pd.DataFrame(), empty_summary

    work = ledger.copy()
    work["forecast_date"] = pd.to_datetime(work["forecast_date"], errors="coerce")
    work["window_end"] = pd.to_datetime(work["window_end"], errors="coerce")
    work = work.dropna(subset=["forecast_date", "window_end"]).sort_values("forecast_date")
    work = work.drop_duplicates("forecast_date", keep="first")

    sv = session_variance.sort_index()
    max_date = sv.index.max()
    realized_tot_list = []
    realized_ov_list = []
    realized_id_list = []
    matured_list = []

    for row in work.itertuples(index=False):
        matured = bool(max_date >= row.window_end)
        matured_list.append(matured)
        if matured:
            fwd = sv.loc[(sv.index > row.forecast_date) & (sv.index <= row.window_end)]
            if len(fwd) > 0 and fwd["total_variance"].notna().all():
                realized_tot_list.append(float(fwd["total_variance"].sum()))
                realized_ov_list.append(float(fwd["overnight_variance"].sum()))
                realized_id_list.append(float(fwd["intraday_variance"].sum()))
                continue
        realized_tot_list.append(np.nan)
        realized_ov_list.append(np.nan)
        realized_id_list.append(np.nan)

    work["matured"] = matured_list
    work["realized_horizon_total_var"] = realized_tot_list
    work["realized_horizon_overnight_var"] = realized_ov_list
    work["realized_horizon_intraday_var"] = realized_id_list

    for col in ("har_forecast_horizon_total_var", "naive_forecast_horizon_total_var"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    both_valid = (
        work["matured"]
        & work["realized_horizon_total_var"].notna()
        & work["har_forecast_horizon_total_var"].notna()
        & work["naive_forecast_horizon_total_var"].notna()
        & (work["realized_horizon_total_var"] > 0)
    )
    work["evaluated"] = both_valid
    work["har_error"] = work["har_forecast_horizon_total_var"] - work["realized_horizon_total_var"]
    work["naive_error"] = work["naive_forecast_horizon_total_var"] - work["realized_horizon_total_var"]
    work["har_abs_error"] = work["har_error"].abs()
    work["naive_abs_error"] = work["naive_error"].abs()
    work["har_vol_error"] = _var_to_annual_vol(
        work["har_forecast_horizon_total_var"], horizon_days
    ) - _var_to_annual_vol(work["realized_horizon_total_var"], horizon_days)
    work["naive_vol_error"] = _var_to_annual_vol(
        work["naive_forecast_horizon_total_var"], horizon_days
    ) - _var_to_annual_vol(work["realized_horizon_total_var"], horizon_days)
    work["har_qlike"] = _qlike(
        work["realized_horizon_total_var"], work["har_forecast_horizon_total_var"]
    )
    work["naive_qlike"] = _qlike(
        work["realized_horizon_total_var"], work["naive_forecast_horizon_total_var"]
    )

    ev = work.loc[work["evaluated"]]
    pending = int((~work["matured"]).sum())
    if ev.empty:
        summary = dict(empty_summary)
        summary["pending_weeks"] = pending
        return work, summary

    har_mae = float(ev["har_abs_error"].mean())
    naive_mae = float(ev["naive_abs_error"].mean())
    summary = {
        "evaluated_weeks": int(len(ev)),
        "pending_weeks": pending,
        "har_mae": har_mae,
        "naive_mae": naive_mae,
        "har_rmse": float(np.sqrt(np.square(ev["har_error"]).mean())),
        "naive_rmse": float(np.sqrt(np.square(ev["naive_error"]).mean())),
        "har_bias": float(ev["har_error"].mean()),
        "naive_bias": float(ev["naive_error"].mean()),
        "har_vol_mae": float(ev["har_vol_error"].abs().mean()),
        "naive_vol_mae": float(ev["naive_vol_error"].abs().mean()),
        "har_qlike": float(ev["har_qlike"].mean()),
        "naive_qlike": float(ev["naive_qlike"].mean()),
        "har_win_rate": float((ev["har_abs_error"] < ev["naive_abs_error"]).mean()),
        "mae_skill_vs_naive": float(1.0 - har_mae / naive_mae) if naive_mae > 0 else np.nan,
    }
    return work, summary


def build_replay_report(
    ohlcv: pd.DataFrame,
    option_chain: pd.DataFrame | None = None,
    replay_date: str | pd.Timestamp | None = None,
    horizon_days: int = 7,
    min_train: int = 30,
    train_window: int = 504,
    prefer_matured: bool = True,
) -> dict[str, Any]:
    """Replay what was known at ``replay_date`` close vs the following ``horizon_days``."""
    full_sv = prepare_session_variance(ohlcv)
    max_date = full_sv.index.max()

    if replay_date is None:
        if prefer_matured:
            cutoff = max_date - pd.Timedelta(days=horizon_days)
            matured_dates = full_sv.index[full_sv.index <= cutoff]
            chosen_date = matured_dates[-1] if len(matured_dates) > 0 else max_date
        else:
            chosen_date = max_date
    else:
        target = pd.Timestamp(replay_date).normalize()
        eligible = full_sv.index[full_sv.index <= target]
        if len(eligible) == 0:
            raise ValueError(f"No sessions available on or before replay_date={target.date()}.")
        chosen_date = eligible[-1]

    # Strict point-in-time slice: nothing after chosen_date may enter the forecast.
    ohlcv_copy = ohlcv.copy()
    ohlcv_copy["_session_date"] = pd.to_datetime(_parse_session_dates(ohlcv_copy["timestamp"]))
    ohlcv_known = ohlcv_copy.loc[ohlcv_copy["_session_date"] <= chosen_date].drop(
        columns=["_session_date"]
    )
    known_sv = prepare_session_variance(ohlcv_known)
    known_fc = forecast_horizon_total_variance(
        known_sv, horizon_days=horizon_days, min_train=min_train, train_window=train_window
    )
    row = known_fc.loc[chosen_date]

    implied_iv = np.nan
    implied_total_var = np.nan
    chain_snapshot_rows = 0
    if option_chain is not None and not option_chain.empty:
        ch_copy = option_chain.copy()
        ch_copy["_session_date"] = pd.to_datetime(_parse_session_dates(ch_copy["timestamp"]))
        ch_known = ch_copy.loc[ch_copy["_session_date"] == chosen_date].drop(
            columns=["_session_date"]
        )
        chain_snapshot_rows = int(len(ch_known))
        if not ch_known.empty:
            daily_iv = _daily_implied_iv(ch_known, target_dte=horizon_days)
            if not daily_iv.empty:
                implied_iv = float(daily_iv["implied_iv"].iloc[-1])
                implied_total_var = float((implied_iv**2) * (horizon_days / 365.0))

    window_end = chosen_date + pd.Timedelta(days=horizon_days)
    outcome_matured = bool(max_date >= window_end)
    if outcome_matured:
        daily_breakdown = full_sv.loc[
            (full_sv.index > chosen_date) & (full_sv.index <= window_end),
            [
                "session_close",
                "overnight_return",
                "overnight_variance",
                "intraday_variance",
                "total_variance",
            ],
        ].copy()
        realized_valid = len(daily_breakdown) > 0 and daily_breakdown["total_variance"].notna().all()
    else:
        daily_breakdown = pd.DataFrame()
        realized_valid = False

    realized_tot = float(daily_breakdown["total_variance"].sum()) if realized_valid else np.nan
    realized_ov = float(daily_breakdown["overnight_variance"].sum()) if realized_valid else np.nan
    realized_id = float(daily_breakdown["intraday_variance"].sum()) if realized_valid else np.nan
    har_fc = float(row["har_forecast_horizon_total_var"])
    naive_fc = float(row["naive_forecast_horizon_total_var"])
    har_err = har_fc - realized_tot if (realized_valid and np.isfinite(har_fc)) else np.nan
    naive_err = naive_fc - realized_tot if (realized_valid and np.isfinite(naive_fc)) else np.nan

    if np.isfinite(har_err) and np.isfinite(naive_err):
        if abs(har_err) < abs(naive_err):
            closer = "HAR-RV"
        elif abs(naive_err) < abs(har_err):
            closer = "Repeat Last Week"
        else:
            closer = "Tie"
    else:
        closer = "Unavailable"

    lw_tot = float(row["last_week_total_var"])
    lw_ov = float(row["last_week_overnight_var"])
    return {
        "replay_date": chosen_date,
        "window_end": window_end,
        "horizon_days": int(horizon_days),
        "known": {
            "sessions_known": int(len(known_sv)),
            "first_session": known_sv.index.min(),
            "spot_close": float(row["session_close"]),
            "chain_rows_on_date": chain_snapshot_rows,
            "implied_iv": implied_iv,
            "implied_horizon_total_var": implied_total_var,
            "last_week_total_var": lw_tot,
            "last_week_overnight_share": (lw_ov / lw_tot) if (np.isfinite(lw_tot) and lw_tot > 0) else np.nan,
            "expected_horizon_sessions": int(row["expected_horizon_sessions"]),
            "train_windows_used": int(row["train_windows_used"]),
            "har_forecast_horizon_total_var": har_fc,
            "har_forecast_vol": float(row["har_forecast_vol"]),
            "naive_forecast_horizon_total_var": naive_fc,
            "naive_forecast_vol": float(row["naive_forecast_vol"]),
            "vrp_horizon_total_var": (
                implied_total_var - har_fc
                if (np.isfinite(implied_total_var) and np.isfinite(har_fc))
                else np.nan
            ),
        },
        "outcome": {
            "matured": outcome_matured,
            "realized_sessions": int(len(daily_breakdown)) if realized_valid else 0,
            "realized_horizon_total_var": realized_tot,
            "realized_horizon_vol": float(_var_to_annual_vol(realized_tot, horizon_days))
            if realized_valid
            else np.nan,
            "realized_overnight_var": realized_ov,
            "realized_intraday_var": realized_id,
            "realized_overnight_share": (realized_ov / realized_tot)
            if (realized_valid and realized_tot > 0)
            else np.nan,
            "har_error": har_err,
            "naive_error": naive_err,
            "closer_model": closer,
        },
        "daily_breakdown": daily_breakdown,
    }
