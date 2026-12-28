from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from quant import calculate_skew_spread, calculate_vrp


st.set_page_config(page_title="Indian Options Volatility Monitor", layout="wide")
st.title("Indian Options Volatility Monitor")
st.caption(
    "Research dashboard only. It does not fetch live data, recommend trades, or place orders."
)


def read_input(uploaded_file, local_path: str) -> pd.DataFrame | None:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    try:
        return pd.read_csv(local_path)
    except FileNotFoundError:
        return None


tab_vrp, tab_skew = st.tabs(["Daily VRP + HAR-RV", "IV skew + term spread"])

with tab_vrp:
    st.subheader("Daily variance-premium proxy")
    ohlcv_file = st.file_uploader(
        "Intraday OHLCV CSV", type="csv", key="vrp_ohlcv"
    )
    vrp_chain_file = st.file_uploader(
        "Historical option-chain CSV", type="csv", key="vrp_chain"
    )
    target_dte = st.number_input(
        "Target option tenor (calendar days)", min_value=1, max_value=90, value=7
    )
    ohlcv_data = read_input(ohlcv_file, "data/intraday_ohlcv.csv")
    chain_data = read_input(vrp_chain_file, "data/option_chain.csv")
    if ohlcv_data is not None and chain_data is not None:
        try:
            vrp = calculate_vrp(
                ohlcv_data,
                chain_data,
                target_dte=int(target_dte),
            )
            latest = vrp.dropna(subset=["vrp"]).iloc[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Implied volatility", f"{latest['implied_iv']:.2%}")
            c2.metric("VRP proxy", f"{latest['vrp']:.4f}")
            c3.metric(
                "Prior-history z-score",
                "Not available"
                if pd.isna(latest["vrp_zscore"])
                else f"{latest['vrp_zscore']:.2f}",
            )
            chart = px.line(
                vrp.reset_index(),
                x="date",
                y="vrp_zscore",
                title="VRP z-score (prior observations only)",
            )
            chart.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(chart, use_container_width=True)
            if bool(latest["entered_top_quartile"]):
                st.warning(
                    "VRP newly entered its trailing upper quartile. Research alert only; not a trade instruction."
                )
            st.dataframe(vrp.tail(20), use_container_width=True)
        except (ValueError, KeyError) as error:
            st.error(str(error))
    else:
        st.info("Upload both CSVs using the README data contract to calculate VRP.")

with tab_skew:
    st.subheader("25-delta skew and ATM term spread")
    skew_chain_file = st.file_uploader(
        "Historical option-chain snapshots CSV", type="csv", key="skew_chain"
    )
    lookback = st.number_input(
        "Z-score lookback (samples)", min_value=20, max_value=5000, value=260
    )
    chain_data = read_input(skew_chain_file, "data/option_chain.csv")
    if chain_data is not None:
        try:
            skew = calculate_skew_spread(chain_data, lookback=int(lookback))
            latest = skew.iloc[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "25-delta put-call IV",
                f"{latest['risk_reversal_25d']:.2%}"
                if pd.notna(latest["risk_reversal_25d"])
                else "Not available",
            )
            c2.metric(
                "Skew z-score",
                f"{latest['risk_reversal_25d_zscore']:.2f}"
                if pd.notna(latest["risk_reversal_25d_zscore"])
                else "Not available",
            )
            c3.metric(
                "7D minus 30D ATM IV",
                f"{latest['term_spread']:.2%}"
                if pd.notna(latest["term_spread"])
                else "Not available",
            )
            chart = px.line(
                skew.reset_index(),
                x="timestamp",
                y=["risk_reversal_25d_zscore", "term_spread_zscore"],
                title="Skew and term-spread z-scores",
            )
            chart.add_hline(y=2, line_dash="dash", line_color="red")
            chart.add_hline(y=-2, line_dash="dash", line_color="blue")
            chart.add_hline(y=0, line_dash="dot", line_color="gray")
            st.plotly_chart(chart, use_container_width=True)
            st.dataframe(skew.tail(100), use_container_width=True)
        except (ValueError, KeyError) as error:
            st.error(str(error))
    else:
        st.info("Upload historical option-chain snapshots using the README data contract.")
