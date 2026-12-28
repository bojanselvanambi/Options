from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["expiry"] = pd.to_datetime(data["expiry"], errors="coerce")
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
