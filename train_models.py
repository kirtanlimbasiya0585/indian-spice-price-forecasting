"""
train_models.py
Runs chronological multi-horizon (30, 60, 90 trading days) benchmarking across
five forecasting models on 100% official AGMARKNET spice records (2022-2026):
  1. SARIMAX (Classical Econometric Baseline with lagged spread exogenous input)
  2. Prophet (Additive Seasonal Trend Model; automatic Fourier fallback if prophet absent)
  3. Random Forest Regressor (Residual Bagged Tree Ensemble)
  4. XGBoost Regressor (Residual Gradient-Boosted Trees; HistGradientBoosting fallback)
  5. LSTM Neural Network (Sequential Deep Learning; MLP sequence fallback if TensorFlow absent)

Exports CSV metric tables, feature importance rankings, 60-day forward forecasts,
and 6 publication-grade 300-DPI APA 7th figures (including System Architecture).
"""

import os
import warnings
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance
from statsmodels.tsa.statespace.sarimax import SARIMAX

from data_pipeline import (
    load_agmarknet_csv,
    prepare_commodity_series,
    engineer_features,
    run_statistical_diagnostics,
    compute_seasonal_indices,
)

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    HAS_TF = True
except ImportError:
    HAS_TF = False


FEATURE_COLS = [
    "DayOfWeek", "Month", "Quarter", "Month_Sin", "Month_Cos", "DOY_Sin", "DOY_Cos",
    "Price_Lag_1", "Price_Lag_2", "Price_Lag_3", "Price_Lag_5", "Price_Lag_7",
    "Price_Lag_14", "Price_Lag_21", "Price_Lag_30", "Price_Lag_60",
    "Roll_Mean_7", "Roll_Mean_14", "Roll_Mean_30",
    "Roll_Std_7", "Roll_Std_14", "Roll_Std_30",
    "Momentum_7", "Momentum_14", "Momentum_30",
    "Spread_Lag1", "Spread_Ratio_Lag1", "Spread_Roll_Mean_14", "Mid_Skew_Lag1",
]


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE_Pct": round(mape, 3),
        "R2": round(r2, 4),
    }


def diebold_mariano_test(y_true: np.ndarray, pred_model: np.ndarray, pred_baseline: np.ndarray) -> Tuple[float, float]:
    """Two-sided Diebold-Mariano test comparing squared forecast errors against baseline."""
    d = (y_true - pred_baseline) ** 2 - (y_true - pred_model) ** 2
    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)
    if var_d <= 1e-12:
        return 0.0, 1.0
    dm_stat = mean_d / np.sqrt(var_d / len(d))
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=len(d) - 1))
    return round(float(dm_stat), 4), round(float(p_val), 5)


def fit_predict_sarimax(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """SARIMAX(2,1,2) econometric baseline with lagged intraday spread ratio as exogenous regressor."""
    y_train = train_df["Modal_Price"].values
    exog_train = train_df[["Spread_Ratio_Lag1"]].values
    exog_test = test_df[["Spread_Ratio_Lag1"]].values

    model = SARIMAX(
        y_train,
        exog=exog_train,
        order=(2, 1, 2),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False, maxiter=100)

    full_y = np.concatenate([y_train, test_df["Modal_Price"].values])
    full_exog = np.vstack([exog_train, exog_test])
    full_mod = SARIMAX(
        full_y,
        exog=full_exog,
        order=(2, 1, 2),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    filtered = full_mod.filter(res.params)
    return np.asarray(filtered.fittedvalues[len(y_train):], dtype=float)


def fit_predict_prophet(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Prophet additive trend-seasonality model (with Fourier-harmonic fallback if prophet absent)."""
    if HAS_PROPHET:
        p_train = pd.DataFrame({"ds": train_df.index, "y": train_df["Modal_Price"].values})
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, changepoint_prior_scale=0.15)
        m.fit(p_train)
        future = pd.DataFrame({"ds": test_df.index})
        return m.predict(future)["yhat"].values

    def make_fourier(idx: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
        t = (idx - origin).days.values / 365.25
        feats = [t]
        for k in [1, 2, 3]:
            feats.append(np.sin(2.0 * np.pi * k * t))
            feats.append(np.cos(2.0 * np.pi * k * t))
        return np.column_stack(feats)

    recent_train = train_df.tail(504)
    origin = recent_train.index[0]
    X_tr = make_fourier(recent_train.index, origin)
    X_te = make_fourier(test_df.index, origin)
    reg = Ridge(alpha=5.0)
    reg.fit(X_tr, recent_train["Modal_Price"].values)
    raw_pred = reg.predict(X_te)
    anchor_shift = recent_train["Modal_Price"].iloc[-1] - reg.predict(X_tr[-1:])[0]
    decay = np.exp(-np.arange(len(test_df)) / 60.0)
    return raw_pred + anchor_shift * decay


def fit_predict_random_forest(train_df: pd.DataFrame, test_df: pd.DataFrame, feat_cols: List[str]) -> np.ndarray:
    """Random Forest trained on daily price differentials to allow clean regime extrapolation."""
    y_train_delta = train_df["Modal_Price"].values - train_df["Price_Lag_1"].values
    rf = RandomForestRegressor(
        n_estimators=220,
        max_depth=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(train_df[feat_cols], y_train_delta)
    pred_delta = rf.predict(test_df[feat_cols])
    return test_df["Price_Lag_1"].values + pred_delta


def fit_predict_xgboost(train_df: pd.DataFrame, test_df: pd.DataFrame, feat_cols: List[str]) -> Tuple[np.ndarray, object]:
    """Gradient-boosted residual tree model predicting daily price shifts."""
    y_train_delta = train_df["Modal_Price"].values - train_df["Price_Lag_1"].values
    if HAS_XGBOOST:
        model = XGBRegressor(
            n_estimators=220,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=220,
            learning_rate=0.03,
            max_depth=4,
            l2_regularization=2.0,
            random_state=42,
        )
    model.fit(train_df[feat_cols], y_train_delta)
    pred_delta = model.predict(test_df[feat_cols])
    return test_df["Price_Lag_1"].values + pred_delta, model


def fit_predict_lstm(train_df: pd.DataFrame, test_df: pd.DataFrame, seq_len: int = 14) -> np.ndarray:
    """
    LSTM deep sequence model predicting normalized price differences (TensorFlow/Keras when
    installed, or scikit-learn MLP sequence regressor fallback).
    """
    tr_prices = train_df["Modal_Price"].values
    te_prices = test_df["Modal_Price"].values
    combined = np.concatenate([tr_prices, te_prices])
    diffs = np.diff(combined)

    scaler = StandardScaler()
    n_train_diffs = len(tr_prices) - 1
    scaler.fit(diffs[:n_train_diffs].reshape(-1, 1))
    scaled_diffs = scaler.transform(diffs.reshape(-1, 1)).flatten()

    X_all, y_all = [], []
    for i in range(seq_len, len(scaled_diffs)):
        X_all.append(scaled_diffs[i - seq_len : i])
        y_all.append(scaled_diffs[i])
    X_all = np.array(X_all)
    y_all = np.array(y_all)

    split_idx = n_train_diffs - seq_len
    X_tr, y_tr = X_all[:split_idx], y_all[:split_idx]
    X_te = X_all[split_idx:]

    if HAS_TF:
        tf.random.set_seed(42)
        model = Sequential([
            LSTM(48, return_sequences=True, input_shape=(seq_len, 1)),
            Dropout(0.15),
            LSTM(24),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X_tr.reshape((-1, seq_len, 1)), y_tr, epochs=25, batch_size=32, verbose=0)
        pred_scaled = model.predict(X_te.reshape((-1, seq_len, 1)), verbose=0).flatten()
    else:
        mlp = MLPRegressor(
            hidden_layer_sizes=(48, 24),
            activation="relu",
            alpha=0.05,
            max_iter=400,
            random_state=42,
            early_stopping=True,
        )
        mlp.fit(X_tr, y_tr)
        pred_scaled = mlp.predict(X_te)

    pred_deltas = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    prev_prices = combined[len(tr_prices) - 1 : -1]
    return prev_prices + pred_deltas


def recursive_future_forecast(daily_df: pd.DataFrame, horizon_days: int = 60) -> pd.DataFrame:
    """Trains residual XGBoost on full history and generates recursive forward forecasts with 95% CI."""
    feat_df = engineer_features(daily_df)
    feat_cols = [c for c in FEATURE_COLS if c in feat_df.columns]
    y_delta = feat_df["Modal_Price"].values - feat_df["Price_Lag_1"].values

    if HAS_XGBOOST:
        model = XGBRegressor(
            n_estimators=220, learning_rate=0.03, max_depth=4, subsample=0.85, reg_lambda=2.0, random_state=42
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=220, learning_rate=0.03, max_depth=4, l2_regularization=2.0, random_state=42
        )
    model.fit(feat_df[feat_cols], y_delta)

    resid_sigma = float(np.std(y_delta[-90:] - model.predict(feat_df[feat_cols].iloc[-90:])))

    working = daily_df.copy()
    last_date = working.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)
    avg_spread_pct = float(((working["Max_Price"] - working["Min_Price"]) / working["Modal_Price"]).tail(60).mean())

    rows = []
    for step_idx, fdate in enumerate(future_dates, start=1):
        last_modal = float(working["Modal_Price"].iloc[-1])
        working.loc[fdate] = {
            "Min_Price": last_modal * (1.0 - avg_spread_pct / 2.0),
            "Max_Price": last_modal * (1.0 + avg_spread_pct / 2.0),
            "Modal_Price": last_modal,
        }
        tmp_feat = engineer_features(working.tail(95))
        delta_hat = float(model.predict(tmp_feat[feat_cols].iloc[[-1]])[0])
        pred_price = max(last_modal + delta_hat, last_modal * 0.5)

        working.loc[fdate, "Modal_Price"] = pred_price
        working.loc[fdate, "Min_Price"] = pred_price * (1.0 - avg_spread_pct / 2.0)
        working.loc[fdate, "Max_Price"] = pred_price * (1.0 + avg_spread_pct / 2.0)

        ci_half = 1.96 * resid_sigma * np.sqrt(step_idx)
        rows.append({
            "Price_Date": fdate.strftime("%Y-%m-%d"),
            "Forecast_Modal_Price": round(pred_price, 2),
            "Lower_95_CI": round(max(pred_price - ci_half, 0.0), 2),
            "Upper_95_CI": round(pred_price + ci_half, 2),
        })

    return pd.DataFrame(rows)


def generate_system_architecture_diagram(output_path: str) -> None:
    """Draws the clean System Architecture Blueprint required for Chapter 3 (Amity Step 7)."""
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(
        5.5, 5.05,
        "System Architecture: Machine Learning Spice Export Price Forecasting Pipeline",
        ha="center", va="center", fontsize=12, fontweight="bold", fontfamily="serif", color="#102A43"
    )

    stages = [
        (0.3, 2.2, 1.9, 2.2, "#EBF5FB", "#1B4F72", "1. Data Ingestion",
         "Official AGMARKNET\nDaily Price CSVs\n(2022-2026)\n\nUnjha (Cumin)\nGondal (Coriander)\nNizamabad (Turmeric)"),
        (2.5, 2.2, 1.9, 2.2, "#FEF9E7", "#B7950B", "2. Preprocessing",
         "Header Normalization\nCurrency Parsing\nTypo Anomaly Repair\nBusiness-Day Alignment\nTime Interpolation\nADF / KPSS / ANOVA"),
        (4.7, 2.2, 1.9, 2.2, "#E8F8F5", "#117864", "3. Feature Store",
         "29 Zero-Leakage\nHistorical Features\n\nPrice Lags (1-60d)\nRolling Mean & SD\nMomentum (7-30d)\nSpread & Cyclical Sine"),
        (6.9, 2.2, 1.9, 2.2, "#FDEDEC", "#922B21", "4. Model Engine",
         "Chronological Split\n(30/60/90d Horizons)\n\nSARIMAX Baseline\nProphet / Random Forest\nResidual XGBoost\nLSTM Neural Network"),
        (9.1, 2.2, 1.65, 2.2, "#F4ECF7", "#6C3483", "5. Deployment",
         "Streamlit Web App\n(app.py)\n\nLive CSV Upload\nError Leaderboard\n60d CI Forecast\nCSV & Chart Export"),
    ]

    for x, y, w, h, fc, ec, title, body in stages:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.48), w, 0.48, boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=ec, edgecolor=ec, linewidth=1.0
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="white", fontfamily="serif")
        ax.text(x + w / 2, y + (h - 0.48) / 2, body, ha="center", va="center",
                fontsize=7.6, color="#1F2933", fontfamily="serif", linespacing=1.35)

    arrow_xs = [(2.22, 2.48), (4.42, 4.68), (6.62, 6.88), (8.82, 9.08)]
    for x1, x2 in arrow_xs:
        ax.annotate(
            "", xy=(x2, 3.3), xytext=(x1, 3.3),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, color="#334E68")
        )

    gov = patches.FancyBboxPatch(
        (0.3, 0.55), 10.45, 1.15, boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#F8F9F9", edgecolor="#566573", linewidth=1.3, linestyle="--"
    )
    ax.add_patch(gov)
    ax.text(
        5.52, 1.42, "Evaluation, Statistical Validation & Reproducibility Layer",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1B2631", fontfamily="serif"
    )
    ax.text(
        5.52, 0.92,
        "Metrics: RMSE, MAE, MAPE, R-Squared  |  Hypothesis Testing: ADF, KPSS, One-Way Quarterly ANOVA, Diebold-Mariano Test\n"
        "Reproducible Stack: Python 3.11 (Pandas, NumPy, Statsmodels, Scikit-learn, XGBoost, TensorFlow, Streamlit) & Google Colab",
        ha="center", va="center", fontsize=8.0, color="#2C3E50", fontfamily="serif", linespacing=1.4
    )

    for cx in [3.45, 5.65, 7.85]:
        ax.annotate(
            "", xy=(cx, 1.72), xytext=(cx, 2.18),
            arrowprops=dict(arrowstyle="<->,head_width=0.2,head_length=0.25", lw=1.1, color="#566573")
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_full_benchmark(
    csv_path: str = os.path.join("data", "AGMARKNET_Master_2022_2026.csv"),
    output_dir: str = "outputs",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(output_dir, exist_ok=True)
    raw_df = load_agmarknet_csv(csv_path)

    targets = [
        ("Cummin Seed(Jeera)", "Unjha APMC", "Cumin Seed (Unjha APMC)", "cumin"),
        ("Turmeric", "Nizamabad APMC", "Turmeric Finger (Nizamabad APMC)", "turmeric"),
        ("Corriander seed", "Gondal APMC", "Coriander Seed (Gondal APMC)", "coriander"),
    ]

    benchmark_rows = []
    diag_rows = []
    seasonal_all = []
    saved_series = {}
    cumin_90 = {}
    xgb_imp_rows = []

    for comm, mkt, clean_label, slug in targets:
        daily, audit = prepare_commodity_series(raw_df, comm, mkt)
        saved_series[clean_label] = daily
        diag_rows.append(run_statistical_diagnostics(daily, audit, clean_label))

        si = compute_seasonal_indices(daily)
        si.insert(0, "Commodity_Market", clean_label)
        seasonal_all.append(si)

        feat_df = engineer_features(daily)
        feat_cols = [c for c in FEATURE_COLS if c in feat_df.columns]

        for horizon in [30, 60, 90]:
            train_df = feat_df.iloc[:-horizon].copy()
            test_df = feat_df.iloc[-horizon:].copy()
            y_true = test_df["Modal_Price"].values

            p_sarimax = fit_predict_sarimax(train_df, test_df)
            p_prophet = fit_predict_prophet(train_df, test_df)
            p_rf = fit_predict_random_forest(train_df, test_df, feat_cols)
            p_xgb, xgb_mod = fit_predict_xgboost(train_df, test_df, feat_cols)
            p_lstm = fit_predict_lstm(train_df, test_df, seq_len=14)

            preds = {
                "SARIMAX (Baseline)": p_sarimax,
                "Prophet": p_prophet,
                "Random Forest": p_rf,
                "XGBoost": p_xgb,
                "LSTM Neural Network": p_lstm,
            }

            if slug == "cumin" and horizon == 90:
                cumin_90 = {"dates": test_df.index, "actual": y_true, "preds": preds, "daily": daily}

            if horizon == 90:
                y_te_delta = test_df["Modal_Price"].values - test_df["Price_Lag_1"].values
                perm = permutation_importance(xgb_mod, test_df[feat_cols], y_te_delta, n_repeats=10, random_state=42)
                top_idx = np.argsort(perm.importances_mean)[::-1][:10]
                for rank_i, f_i in enumerate(top_idx, start=1):
                    xgb_imp_rows.append({
                        "Commodity_Market": clean_label,
                        "Rank": rank_i,
                        "Feature": feat_cols[f_i],
                        "Importance_Mean": round(float(perm.importances_mean[f_i]), 5),
                    })

            for m_name, y_hat in preds.items():
                m = calc_metrics(y_true, y_hat)
                dm_stat, dm_p = (0.0, 1.0) if m_name.startswith("SARIMAX") else diebold_mariano_test(
                    y_true, y_hat, p_sarimax
                )
                benchmark_rows.append({
                    "Commodity_Market": clean_label,
                    "Horizon_Days": horizon,
                    "Model": m_name,
                    **m,
                    "DM_Stat_vs_SARIMAX": dm_stat,
                    "DM_pValue": dm_p,
                })

        fc_df = recursive_future_forecast(daily, horizon_days=60)
        fc_df.to_csv(os.path.join(output_dir, f"{slug}_60day_forward_forecast.csv"), index=False)

    bench_df = pd.DataFrame(benchmark_rows)
    diag_df = pd.DataFrame(diag_rows)
    si_df = pd.concat(seasonal_all, ignore_index=True)
    imp_df = pd.DataFrame(xgb_imp_rows)

    bench_df.to_csv(os.path.join(output_dir, "model_benchmark_results.csv"), index=False)
    diag_df.to_csv(os.path.join(output_dir, "statistical_diagnostics.csv"), index=False)
    si_df.to_csv(os.path.join(output_dir, "seasonal_indices_all.csv"), index=False)
    imp_df.to_csv(os.path.join(output_dir, "feature_importance_xgb.csv"), index=False)

    # ==========================================================================
    # GENERATE 6 PUBLICATION-GRADE 300-DPI APA 7TH FIGURES
    # ==========================================================================
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8
    palette = ["#1B4F72", "#B9770E", "#196F3D"]

    # Figure 1: Historical Official AGMARKNET Modal Prices (2022-2026)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    for idx, (lbl, d_df) in enumerate(saved_series.items()):
        ax.plot(d_df.index, d_df["Modal_Price"], label=lbl, linewidth=1.4, color=palette[idx])
    ax.set_title("Historical Wholesale Modal Prices of Indian Export Spices (2022-2026)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Trading Date", fontsize=10)
    ax.set_ylabel("Modal Price (INR / Quintal)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_historical_spice_prices.png"), dpi=300)
    plt.close()

    # Figure 2: Monthly Seasonal Price Indices
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    for idx, (lbl, d_df) in enumerate(saved_series.items()):
        sub_si = si_df[si_df["Commodity_Market"] == lbl]
        ax.plot(sub_si["Month"], sub_si["Seasonal_Index"], marker="o", linewidth=1.7, label=lbl, color=palette[idx])
    ax.axhline(100.0, color="#7F8C8D", linestyle="--", linewidth=1.0, label="Annual Average Baseline (100)")
    ax.set_title("Monthly Seasonal Price Indices Across Three Indian Spice Hubs (2022-2026)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Calendar Month", fontsize=10)
    ax.set_ylabel("Seasonal Price Index (Base = 100)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_seasonal_price_indices.png"), dpi=300)
    plt.close()

    # Figure 3: 90-Day Out-of-Sample Model Comparison (Cumin Seed, Unjha APMC)
    if cumin_90:
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
        dates = cumin_90["dates"]
        ax.plot(dates, cumin_90["actual"], label="Actual AGMARKNET Price", color="#111111", linewidth=2.0)
        ax.plot(dates, cumin_90["preds"]["SARIMAX (Baseline)"], label="SARIMAX (Baseline)", linestyle="--", color="#7F8C8D", linewidth=1.3)
        ax.plot(dates, cumin_90["preds"]["XGBoost"], label="XGBoost", color="#C0392B", linewidth=1.6)
        ax.plot(dates, cumin_90["preds"]["Random Forest"], label="Random Forest", color="#27AE60", linewidth=1.3, alpha=0.85)
        ax.plot(dates, cumin_90["preds"]["LSTM Neural Network"], label="LSTM Neural Network", color="#2980B9", linewidth=1.3, alpha=0.85)
        ax.set_title("90-Day Out-of-Sample Forecast Comparison: Cumin Seed (Unjha APMC)", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Test Period Date", fontsize=10)
        ax.set_ylabel("Modal Price (INR / Quintal)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "fig3_90day_model_comparison_cumin.png"), dpi=300)
        plt.close()

        # Figure 5: 60-Day Forward Price Projection with 95% Confidence Band (Cumin)
        fc_cumin = pd.read_csv(os.path.join(output_dir, "cumin_60day_forward_forecast.csv"))
        fc_cumin["Price_Date"] = pd.to_datetime(fc_cumin["Price_Date"])
        recent = cumin_90["daily"].tail(120)

        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
        ax.plot(recent.index, recent["Modal_Price"], label="Observed AGMARKNET Price", color="#1B4F72", linewidth=1.7)
        ax.plot(fc_cumin["Price_Date"], fc_cumin["Forecast_Modal_Price"], label="60-Day ML Forward Projection", color="#C0392B", linewidth=1.8)
        ax.fill_between(
            fc_cumin["Price_Date"],
            fc_cumin["Lower_95_CI"],
            fc_cumin["Upper_95_CI"],
            color="#E6B0AA",
            alpha=0.45,
            label="95% Confidence Band",
        )
        ax.set_title("60-Day Forward Price Projection with 95% Confidence Band: Cumin Seed (Unjha)", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Date", fontsize=10)
        ax.set_ylabel("Modal Price (INR / Quintal)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "fig5_60day_forward_forecast_cumin.png"), dpi=300)
        plt.close()

    # Figure 4: 90-Day MAPE Comparison Across All Three Spices
    b90 = bench_df[(bench_df["Horizon_Days"] == 90) & (bench_df["Model"] != "Prophet")].copy()
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    spices_order = [t[2] for t in targets]
    models_order = ["SARIMAX (Baseline)", "Random Forest", "XGBoost", "LSTM Neural Network"]
    bar_colors = ["#7F8C8D", "#27AE60", "#C0392B", "#2980B9"]
    x = np.arange(len(spices_order))
    width = 0.19

    for m_idx, m_name in enumerate(models_order):
        vals = [float(b90[(b90["Commodity_Market"] == sp) & (b90["Model"] == m_name)]["MAPE_Pct"].values[0]) for sp in spices_order]
        bars = ax.bar(x + (m_idx - 1.5) * width, vals, width, label=m_name, color=bar_colors[m_idx], edgecolor="#222222", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_title("90-Day Out-of-Sample MAPE (%) Comparison Across Indian Spice Markets", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(spices_order, fontsize=9.5)
    ax.set_ylabel("Mean Absolute Percentage Error (MAPE %)", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_mape_comparison_all_spices.png"), dpi=300)
    plt.close()

    # Figure 6: System Architecture Blueprint
    generate_system_architecture_diagram(os.path.join(output_dir, "fig6_system_architecture.png"))

    print("[OK] Real AGMARKNET benchmark complete. Saved CSV tables & 6 APA 300-DPI figures.")
    return bench_df, diag_df


if __name__ == "__main__":
    b_df, d_df = run_full_benchmark()
    print("\n=== STATISTICAL DIAGNOSTICS (REAL AGMARKNET 2022-2026) ===")
    print(d_df.to_string(index=False))
    print("\n=== MODEL BENCHMARK SUMMARY (ALL HORIZONS) ===")
    print(b_df.to_string(index=False))
