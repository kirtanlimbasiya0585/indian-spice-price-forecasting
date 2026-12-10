"""
app.py
Interactive Streamlit Web Application for Forecasting Indian Agricultural Spice Export Prices.
Cloud-optimized for Streamlit Community Cloud (free tier) using 100% official AGMARKNET data (2022-2026).
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from data_pipeline import (
    load_agmarknet_csv,
    prepare_commodity_series,
    engineer_features,
    run_statistical_diagnostics,
    compute_seasonal_indices,
)
from train_models import (
    FEATURE_COLS,
    calc_metrics,
    diebold_mariano_test,
    fit_predict_sarimax,
    fit_predict_prophet,
    fit_predict_random_forest,
    fit_predict_xgboost,
    fit_predict_lstm,
    recursive_future_forecast,
)

st.set_page_config(
    page_title="Indian Spice Export Price Forecaster | BCA Data Science",
    layout="wide",
)


@st.cache_data(max_entries=5, ttl="1h")
def load_default_dataset(path: str) -> pd.DataFrame:
    return load_agmarknet_csv(path)


@st.cache_data(max_entries=10, ttl="1h")
def run_cached_benchmark(daily_df: pd.DataFrame, eval_horizon: int):
    feat_df = engineer_features(daily_df)
    feat_cols = [c for c in FEATURE_COLS if c in feat_df.columns]
    train_df = feat_df.iloc[:-eval_horizon].copy()
    test_df = feat_df.iloc[-eval_horizon:].copy()
    y_true = test_df["Modal_Price"].values

    p_sarimax = fit_predict_sarimax(train_df, test_df)
    p_prophet = fit_predict_prophet(train_df, test_df)
    p_rf = fit_predict_random_forest(train_df, test_df, feat_cols)
    p_xgb, _ = fit_predict_xgboost(train_df, test_df, feat_cols)
    p_lstm = fit_predict_lstm(train_df, test_df, seq_len=14)

    preds_dict = {
        "SARIMAX (Baseline)": p_sarimax,
        "Prophet / Additive Fourier": p_prophet,
        "Random Forest": p_rf,
        "XGBoost": p_xgb,
        "Neural Sequence (LSTM/MLP)": p_lstm,
    }

    rows = []
    for name, yhat in preds_dict.items():
        m = calc_metrics(y_true, yhat)
        dm_stat, dm_p = (0.0, 1.0) if name.startswith("SARIMAX") else diebold_mariano_test(
            y_true, yhat, p_sarimax
        )
        rows.append({
            "Model": name,
            **m,
            "DM Stat (vs SARIMAX)": dm_stat,
            "DM p-value": dm_p,
        })

    res_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return test_df.index, y_true, preds_dict, res_df


@st.cache_data(max_entries=10, ttl="1h")
def run_cached_forecast(daily_df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    return recursive_future_forecast(daily_df, horizon_days=horizon_days)


st.title("Machine Learning Forecasting Dashboard: Indian Agricultural Spice Export Prices")
st.caption(
    "Amity University Online | BCA (Data Science) Major Project | "
    "Student: Limbasiya Kirtan Manish (A9922524000230[EL]) | Official AGMARKNET Wholesale Price Pipeline (2022-2026)"
)

st.sidebar.header("1. Data Source")
uploaded_files = st.sidebar.file_uploader(
    "Upload Official AGMARKNET CSV(s) (Optional)",
    type=["csv"],
    accept_multiple_files=True,
    help="Upload one or more raw AGMARKNET Daily Price Report CSV files, or use the built-in 2022-2026 master dataset.",
)

default_csv = (
    os.path.join("data", "AGMARKNET_Master_2022_2026.csv")
    if os.path.exists(os.path.join("data", "AGMARKNET_Master_2022_2026.csv"))
    else "AGMARKNET_Master_2022_2026.csv"
)

if uploaded_files:
    dfs = [load_agmarknet_csv(f) for f in uploaded_files]
    raw_df = pd.concat(dfs, ignore_index=True).sort_values("Price_Date").reset_index(drop=True)
    st.sidebar.success(f"Loaded {len(uploaded_files)} AGMARKNET CSV file(s) ({len(raw_df):,} rows).")
else:
    raw_df = load_default_dataset(default_csv)
    st.sidebar.info(f"Using built-in official AGMARKNET 2022-2026 dataset ({len(raw_df):,} rows).")

commodities = sorted(raw_df["Commodity"].dropna().unique().tolist())
default_comm_idx = commodities.index("Cummin Seed(Jeera)") if "Cummin Seed(Jeera)" in commodities else 0
selected_commodity = st.sidebar.selectbox("Select Spice Commodity", commodities, index=default_comm_idx)

markets = sorted(raw_df.loc[raw_df["Commodity"] == selected_commodity, "Market"].dropna().unique().tolist())
selected_market = st.sidebar.selectbox("Select Wholesale APMC Hub", markets)

varieties = sorted(
    raw_df.loc[
        (raw_df["Commodity"] == selected_commodity) & (raw_df["Market"] == selected_market),
        "Variety",
    ].dropna().unique().tolist()
)
selected_variety = st.sidebar.selectbox("Select Variety", ["All"] + varieties)
var_arg = None if selected_variety == "All" else selected_variety

st.sidebar.header("2. Forecast Configuration")
eval_horizon = st.sidebar.selectbox("Backtest Evaluation Window (Trading Days)", [30, 60, 90], index=2)
future_horizon = st.sidebar.slider("Forward Projection Horizon (Trading Days)", min_value=15, max_value=90, value=60, step=15)

daily_df, audit = prepare_commodity_series(raw_df, selected_commodity, selected_market, var_arg)
label = f"{selected_commodity} ({selected_market})"
diag = run_statistical_diagnostics(daily_df, audit, label)
seasonal_df = compute_seasonal_indices(daily_df)

# KPI Row
latest_price = float(daily_df["Modal_Price"].iloc[-1])
prev_30 = float(daily_df["Modal_Price"].iloc[-min(30, len(daily_df))])
chg_30 = ((latest_price - prev_30) / prev_30) * 100.0
ann_vol = float(daily_df["Modal_Price"].pct_change().std() * np.sqrt(252) * 100.0)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest Modal Price", f"Rs. {latest_price:,.0f} / Qtl", f"{chg_30:+.2f}% (30d)")
k2.metric("5-Year Mean Price", f"Rs. {diag['Mean_Price']:,.0f} / Qtl")
k3.metric("Annualized Volatility", f"{ann_vol:.1f}%")
k4.metric("Raw / Aligned Trading Days", f"{audit['raw_trading_days']:,} / {audit['calendar_business_days']:,}")

if audit["anomalies_repaired"] > 0:
    st.warning(
        f"Data Cleaning Audit: Automatically detected and repaired {audit['anomalies_repaired']} "
        f"reporting typo(s) and interpolated {audit['interpolated_gap_days']} holiday/non-trading gap days."
    )

tab1, tab2, tab3 = st.tabs([
    "Exploratory & Statistical Diagnostics",
    "Model Benchmarking & Diebold-Mariano Test",
    "Forward Price Projection (95% CI)",
])

with tab1:
    c1, c2 = st.columns([2, 1])
    with c1:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(
            x=daily_df.index, y=daily_df["Modal_Price"],
            name="Modal Price (INR/Qtl)", line=dict(color="#1B4F72", width=2)
        ))
        fig_hist.add_trace(go.Scatter(
            x=daily_df.index, y=daily_df["Modal_Price"].rolling(30).mean(),
            name="30-Day Moving Average", line=dict(color="#D35400", dash="dash", width=1.6)
        ))
        fig_hist.update_layout(
            title=f"Historical Price Trend: {label}",
            xaxis_title="Date", yaxis_title="Price (INR / Quintal)", height=420
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        fig_si = px.bar(
            seasonal_df, x="Month", y="Seasonal_Index",
            title="Monthly Seasonal Price Index (Base = 100)",
            color="Seasonal_Index", color_continuous_scale="YlOrRd"
        )
        fig_si.add_hline(y=100, line_dash="dash", line_color="black")
        fig_si.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_si, use_container_width=True)

    st.subheader("Stationarity (ADF / KPSS) & Quarterly Seasonality (ANOVA) Diagnostics")
    diag_tbl = pd.DataFrame([diag]).T.reset_index()
    diag_tbl.columns = ["Metric", "Value"]
    diag_tbl["Value"] = diag_tbl["Value"].astype(str)
    st.dataframe(diag_tbl, use_container_width=True, hide_index=True)

with tab2:
    st.subheader(f"Out-of-Sample Model Leaderboard ({eval_horizon}-Day Chronological Horizon)")
    if st.button("Run Comparative ML Benchmark", type="primary"):
        with st.spinner("Training SARIMAX, Additive Seasonal, Random Forest, XGBoost, and Neural Sequence models..."):
            test_idx, y_true, preds_dict, res_df = run_cached_benchmark(daily_df, eval_horizon)
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Scatter(
                x=test_idx, y=y_true, name="Actual Modal Price",
                line=dict(color="black", width=2.4)
            ))
            for name, yhat in preds_dict.items():
                if not name.startswith("Prophet"):
                    fig_cmp.add_trace(go.Scatter(x=test_idx, y=yhat, name=name, mode="lines"))
            fig_cmp.update_layout(
                title=f"{eval_horizon}-Day Out-of-Sample Forecasts vs Actuals",
                xaxis_title="Date", yaxis_title="Price (INR / Quintal)", height=450
            )
            st.plotly_chart(fig_cmp, use_container_width=True)
    else:
        st.info("Click 'Run Comparative ML Benchmark' to evaluate all five models and compute Diebold-Mariano statistics.")

with tab3:
    st.subheader(f"{future_horizon}-Day Forward Price Forecast with 95% Confidence Band")
    fc_df = run_cached_forecast(daily_df, future_horizon)
    fc_df["Price_Date_dt"] = pd.to_datetime(fc_df["Price_Date"])
    recent_hist = daily_df.tail(90)

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=recent_hist.index, y=recent_hist["Modal_Price"],
        name="Observed AGMARKNET Price", line=dict(color="#1B4F72", width=2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=fc_df["Price_Date_dt"], y=fc_df["Forecast_Modal_Price"],
        name="Forward ML Projection", line=dict(color="#C0392B", width=2.2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([fc_df["Price_Date_dt"], fc_df["Price_Date_dt"][::-1]]),
        y=pd.concat([fc_df["Upper_95_CI"], fc_df["Lower_95_CI"][::-1]]),
        fill="toself", fillcolor="rgba(192, 57, 43, 0.18)",
        line=dict(color="rgba(255,255,255,0)"), name="95% Confidence Band"
    ))
    fig_fc.update_layout(
        title=f"Projected Modal Price Path: {label}",
        xaxis_title="Date", yaxis_title="Price (INR / Quintal)", height=450
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    show_fc = fc_df.drop(columns=["Price_Date_dt"])
    st.dataframe(show_fc.head(20), use_container_width=True, hide_index=True)
    st.download_button(
        "Download Forward Forecast CSV",
        data=show_fc.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_commodity}_{selected_market}_{future_horizon}d_forecast.csv",
        mime="text/csv",
    )
