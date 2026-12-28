import numpy as np
import pandas as pd
import pytest

from quant import calculate_skew_spread, calculate_vrp, har_forecast, prepare_ohlcv
from kotak_adapter import _bs_price, _implied_vol_and_delta, kotak_spot


def _sample_options(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for timestamp in timestamps:
        for dte, expiry in ((7, timestamp.normalize() + pd.Timedelta(days=7)),
                            (30, timestamp.normalize() + pd.Timedelta(days=30))):
            for strike_offset in (-200, 0, 200):
                for option_type, delta, skew in (
                    ("PE", -0.25 if strike_offset == -200 else -0.5, 0.04),
                    ("CE", 0.25 if strike_offset == 200 else 0.5, 0.0),
                ):
                    rows.append(
                        {
                            "timestamp": timestamp,
                            "expiry": expiry,
                            "dte_days": dte,
                            "option_type": option_type,
                            "strike": 22000 + strike_offset,
                            "spot": 22000,
                            "iv": 0.20 + skew + (0.01 if dte == 7 else 0),
                            "delta": delta,
                        }
                    )
    return pd.DataFrame(rows)


def test_prepare_ohlcv_sums_intraday_squared_returns_by_session():
    bars = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-05 09:20", "2026-01-05 09:25", "2026-01-06 09:20",
                 "2026-01-06 09:25"]
            ),
            "close": [100.0, 101.0, 110.0, 111.0],
        }
    )
    actual = prepare_ohlcv(bars)
    expected = np.log(101 / 100) ** 2
    assert len(actual) == 2
    assert actual.iloc[0]["realized_variance"] == pytest.approx(expected)


def test_har_forecast_uses_only_past_rows_and_returns_positive_forecasts():
    index = pd.date_range("2024-01-01", periods=90, freq="B")
    rv = pd.Series(0.0001 * (1 + 0.2 * np.sin(np.arange(90))), index=index)
    first = har_forecast(rv, min_train=20)
    changed_future = rv.copy()
    changed_future.iloc[-1] *= 100
    second = har_forecast(changed_future, min_train=20)
    assert first["har_forecast_daily_variance"].iloc[-2] == pytest.approx(
        second["har_forecast_daily_variance"].iloc[-2]
    )
    assert (first["har_forecast_daily_variance"].dropna() > 0).all()


def test_skew_metrics_have_expected_direction_and_no_lookahead():
    timestamps = pd.date_range("2026-01-01 10:00", periods=80, freq="h")
    options = _sample_options(timestamps)
    result = calculate_skew_spread(options, lookback=20, min_history=10)
    valid = result["risk_reversal_25d"].dropna()
    assert len(valid) > 0
    assert (valid > 0).all()
    assert result["risk_reversal_25d_zscore"].iloc[0] != 2.0


def test_vrp_returns_clear_error_when_target_dte_is_not_covered():
    timestamps = pd.date_range("2025-01-01 09:20", periods=100, freq="B")
    bars = pd.DataFrame(
        {
            "timestamp": np.repeat(timestamps, 2)
            + pd.to_timedelta(np.tile([0, 5], len(timestamps)), unit="m"),
            "close": 22000 + np.arange(len(timestamps) * 2),
        }
    )
    options = _sample_options(timestamps)
    with pytest.raises(ValueError, match="could be matched"):
        calculate_vrp(bars, options, target_dte=60, min_history=10)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_kotak_iv_solver_recovers_theoretical_volatility(option_type):
    spot, strike, years, rate, dividend, volatility = 22000, 22200, 20 / 365, 0.06, 0, 0.22
    price = _bs_price(spot, strike, years, rate, dividend, volatility, option_type)
    actual_iv, delta = _implied_vol_and_delta(
        price, spot, strike, years, rate, dividend, option_type
    )
    assert actual_iv == pytest.approx(volatility, abs=1e-6)
    assert -1 <= delta <= 1


def test_kotak_spot_accepts_list_response_with_exchange_token():
    class StubClient:
        def quotes(self, instrument_tokens, quote_type="all"):
            return [
                {
                    "exchange_token": "Nifty 50",
                    "display_symbol": "Nifty 50",
                    "exchange": "nse_cm",
                    "ltp": "25351.2000",
                }
            ]

    assert kotak_spot(StubClient(), "Nifty 50") == pytest.approx(25351.20)
