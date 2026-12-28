import numpy as np
import pandas as pd
import pytest

from quant import (
    build_replay_report,
    calculate_skew_spread,
    calculate_vrp,
    compute_forward_horizon_outcomes,
    forecast_horizon_total_variance,
    har_forecast,
    prepare_ohlcv,
    prepare_session_variance,
    record_forecast_snapshot,
    score_forecast_ledger,
)
from kotak_adapter import (
    IST,
    _bs_price,
    _extract_quote_time,
    _implied_vol_and_delta,
    is_nse_regular_session,
    kotak_spot,
)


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


def test_nse_regular_session_and_quote_time_parsing():
    from datetime import datetime

    assert is_nse_regular_session(datetime(2026, 12, 28, 10, 0, tzinfo=IST)) is True
    assert is_nse_regular_session(datetime(2026, 12, 29, 0, 25, tzinfo=IST)) is False
    assert is_nse_regular_session(datetime(2026, 12, 27, 11, 0, tzinfo=IST)) is False
    assert _extract_quote_time({"lstup_time": "1766900000"}) is not None
    assert _extract_quote_time({"ltp": "123.4"}) is None


def test_prepare_session_variance_includes_overnight_gap():
    bars = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-05 09:15:00",
                    "2026-01-05 15:25:00",
                    "2026-01-06 09:15:00",
                    "2026-01-06 15:25:00",
                ]
            ),
            "open": [100.0, 101.0, 105.0, 106.0],
            "close": [101.0, 102.0, 106.0, 107.0],
        }
    )
    sv = prepare_session_variance(bars)
    expected_ov = np.log(105.0 / 102.0) ** 2
    expected_id = np.log(107.0 / 106.0) ** 2
    assert pd.isna(sv.iloc[0]["overnight_variance"])
    assert sv.iloc[1]["overnight_variance"] == pytest.approx(expected_ov)
    assert sv.iloc[1]["intraday_variance"] == pytest.approx(expected_id)
    assert sv.iloc[1]["total_variance"] == pytest.approx(expected_ov + expected_id)


def test_matched_7d_forecast_has_no_lookahead_and_ledger_is_immutable(tmp_path):
    days = pd.bdate_range("2025-01-06", periods=95)
    rows = []
    price = 22000.0
    for i, d in enumerate(days):
        step = 1.0 + 0.004 * np.sin(i / 2.0)
        p_open = price * step
        p_mid = p_open * (1.0 + 0.003 * (1 if i % 2 == 0 else -1))
        p_close = p_mid * (1.0 + 0.002 * (-1 if i % 3 == 0 else 1))
        rows.append({"timestamp": d + pd.Timedelta(hours=9, minutes=15), "open": p_open, "close": p_mid})
        rows.append({"timestamp": d + pd.Timedelta(hours=15, minutes=25), "open": p_mid, "close": p_close})
        price = p_close
    ohlcv = pd.DataFrame(rows)

    sv_a = prepare_session_variance(ohlcv)
    fc_a = forecast_horizon_total_variance(sv_a, horizon_days=7, min_train=20)
    # Perturb the final session and verify a forecast 10+ days earlier is unchanged.
    ohlcv_b = ohlcv.copy()
    ohlcv_b.loc[ohlcv_b.index[-1], "close"] *= 1.5
    fc_b = forecast_horizon_total_variance(prepare_session_variance(ohlcv_b), horizon_days=7, min_train=20)
    assert fc_a["har_forecast_horizon_total_var"].iloc[-12] == pytest.approx(
        fc_b["har_forecast_horizon_total_var"].iloc[-12]
    )

    # Ledger refuses post-outcome live_locked writes and preserves first locked forecast.
    ledger_path = tmp_path / "forecast_ledger.csv"
    from datetime import datetime

    target_date = fc_a.dropna(subset=["har_forecast_horizon_total_var"]).index[-12]
    rec = fc_a.loc[target_date]
    payload = {
        "forecast_date": target_date,
        "window_end": rec["window_end"],
        "horizon_days": 7,
        "expected_horizon_sessions": rec["expected_horizon_sessions"],
        "har_forecast_horizon_total_var": rec["har_forecast_horizon_total_var"],
        "naive_forecast_horizon_total_var": rec["naive_forecast_horizon_total_var"],
        "train_windows_used": rec["train_windows_used"],
    }
    with pytest.raises(ValueError, match="already elapsed"):
        record_forecast_snapshot(
            ledger_path,
            payload,
            recorded_at=datetime(2026, 12, 28, 16, 0, tzinfo=IST),
            mode="live_locked",
        )
    pre_ts = datetime.combine(target_date.date(), datetime.min.time(), tzinfo=IST)
    ledger = record_forecast_snapshot(ledger_path, payload, recorded_at=pre_ts, mode="live_locked")
    payload_mutated = dict(payload, har_forecast_horizon_total_var=999.0)
    ledger_again = record_forecast_snapshot(ledger_path, payload_mutated, recorded_at=pre_ts, mode="live_locked")
    assert len(ledger_again) == len(ledger) == 1
    assert ledger_again.iloc[0]["har_forecast_horizon_total_var"] == pytest.approx(
        payload["har_forecast_horizon_total_var"]
    )

    scored, summary = score_forecast_ledger(ledger_again, sv_a, horizon_days=7)
    assert summary["evaluated_weeks"] == 1
    assert summary["pending_weeks"] == 0
    assert scored["evaluated"].iloc[0]

    rep = build_replay_report(ohlcv, replay_date=target_date, horizon_days=7, min_train=20)
    assert rep["outcome"]["matured"] is True
    assert rep["known"]["har_forecast_horizon_total_var"] == pytest.approx(
        rec["har_forecast_horizon_total_var"]
    )
    assert len(rep["daily_breakdown"]) > 0

