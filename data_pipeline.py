"""
data_pipeline.py
Ingestion, official AGMARKNET CSV parsing, anomaly detection, missing-day
interpolation, econometric diagnostics (ADF, KPSS, One-Way ANOVA), seasonal
index computation, and zero-leakage feature engineering.
"""

from typing import Dict, Optional, Tuple, List
import io
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss


COLUMN_ALIASES = {
    "state/ut": "State",
    "state": "State",
    "district": "District",
    "market": "Market",
    "commodity group": "Commodity_Group",
    "commodity": "Commodity",
    "variety": "Variety",
    "grade": "Grade",
    "min price": "Min_Price",
    "min_price": "Min_Price",
    "min price (rs./quintal)": "Min_Price",
    "max price": "Max_Price",
    "max_price": "Max_Price",
    "max price (rs./quintal)": "Max_Price",
    "modal price": "Modal_Price",
    "modal_price": "Modal_Price",
    "modal price (rs./quintal)": "Modal_Price",
    "price unit": "Price_Unit",
    "price_unit": "Price_Unit",
    "price date": "Price_Date",
    "price_date": "Price_Date",
    "arrival date": "Price_Date",
    "date": "Price_Date",
}


def _clean_currency(series: pd.Series) -> pd.Series:
    """Strips Indian currency commas and converts price strings to numeric float64."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    ).astype("float64")


def load_agmarknet_csv(csv_path_or_buffer) -> pd.DataFrame:
    """
    Loads either the consolidated master CSV or raw official AGMARKNET exports
    (automatically detecting and skipping the Row 1 'Daily Price Report-...' banner).
    """
    if isinstance(csv_path_or_buffer, str):
        with open(csv_path_or_buffer, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
        skip = 1 if "daily price report" in first_line.lower() else 0
        df = pd.read_csv(csv_path_or_buffer, skiprows=skip)
    else:
        raw_bytes = csv_path_or_buffer.getvalue() if hasattr(csv_path_or_buffer, "getvalue") else csv_path_or_buffer.read()
        text = raw_bytes.decode("utf-8", errors="ignore") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
        first_line = text.splitlines()[0] if text else ""
        skip = 1 if "daily price report" in first_line.lower() else 0
        df = pd.read_csv(io.StringIO(text), skiprows=skip)

    rename_map = {}
    for col in df.columns:
        key = col.strip().lower()
        if key in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[key]
    df = df.rename(columns=rename_map)

    required = ["Price_Date", "Modal_Price"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. Found: {list(df.columns)}")

    df["Price_Date"] = pd.to_datetime(df["Price_Date"], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["Price_Date"]).copy()

    for col in ["Min_Price", "Max_Price", "Modal_Price"]:
        if col in df.columns:
            df[col] = _clean_currency(df[col])

    df = df.dropna(subset=["Modal_Price"]).copy()

    if "Commodity" not in df.columns:
        df["Commodity"] = "Spice Commodity"
    if "Market" not in df.columns:
        df["Market"] = "Primary APMC"
    if "Variety" not in df.columns:
        df["Variety"] = "Standard"
    if "Min_Price" not in df.columns:
        df["Min_Price"] = df["Modal_Price"] * 0.90
    if "Max_Price" not in df.columns:
        df["Max_Price"] = df["Modal_Price"] * 1.10

    return df.sort_values("Price_Date").reset_index(drop=True)


def prepare_commodity_series(
    df: pd.DataFrame,
    commodity: str,
    market: Optional[str] = None,
    variety: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Filters a specific commodity, market, and optional variety, corrects documented
    AGMARKNET data-entry anomalies (e.g., 10x max-price typo spikes), aligns to a
    continuous Monday-Friday trading calendar, and imputes holiday/reporting gaps
    via time-based linear interpolation.
    """
    sub = df[df["Commodity"] == commodity].copy()
    if market is not None and "Market" in sub.columns:
        sub = sub[sub["Market"] == market].copy()
    if variety is not None and "Variety" in sub.columns:
        sub = sub[sub["Variety"] == variety].copy()

    if sub.empty:
        raise ValueError(f"No rows found for commodity={commodity}, market={market}, variety={variety}")

    raw_obs = int(len(sub))

    # Ensure price columns are strictly float64 (prevents Pandas 3.0+ LossySetitemError on int64 columns)
    for col in ["Min_Price", "Max_Price", "Modal_Price"]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce").astype("float64")

    # 1. Detect and repair extreme data-entry typos in Max_Price / Min_Price
    # Example in raw data: Nizamabad Turmeric 07-07-2026 Max_Price = 171,735 vs Modal = 13,540
    bad_max_mask = sub["Max_Price"] > (2.5 * sub["Modal_Price"])
    bad_min_mask = (sub["Min_Price"] <= 0) | (sub["Min_Price"] > sub["Modal_Price"] * 1.15)
    typo_fixes = int(bad_max_mask.sum() + bad_min_mask.sum())

    if bad_max_mask.any():
        if (~bad_max_mask).any():
            med_upper_ratio = float((sub.loc[~bad_max_mask, "Max_Price"] / sub.loc[~bad_max_mask, "Modal_Price"]).median())
        else:
            med_upper_ratio = 1.15
        sub.loc[bad_max_mask, "Max_Price"] = np.round(
            sub.loc[bad_max_mask, "Modal_Price"] * med_upper_ratio, 2
        ).astype("float64")
    if bad_min_mask.any():
        if (~bad_min_mask).any():
            med_lower_ratio = float((sub.loc[~bad_min_mask, "Min_Price"] / sub.loc[~bad_min_mask, "Modal_Price"]).median())
        else:
            med_lower_ratio = 0.85
        sub.loc[bad_min_mask, "Min_Price"] = np.round(
            sub.loc[bad_min_mask, "Modal_Price"] * med_lower_ratio, 2
        ).astype("float64")

    # Aggregate any duplicate trading-date rows
    daily = (
        sub.groupby("Price_Date", as_index=True)
        .agg({"Min_Price": "mean", "Max_Price": "mean", "Modal_Price": "mean"})
        .sort_index()
    )

    # Reindex to continuous Monday-Friday business calendar
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="B")
    daily = daily.reindex(full_idx)
    daily.index.name = "Price_Date"
    imputed_days = int(daily["Modal_Price"].isna().sum())

    # Time-based linear interpolation across holidays and short reporting pauses
    daily = daily.interpolate(method="time").bfill().ffill()

    # Enforce logical price ordering Min <= Modal <= Max
    daily["Min_Price"] = np.minimum(daily["Min_Price"], daily["Modal_Price"])
    daily["Max_Price"] = np.maximum(daily["Max_Price"], daily["Modal_Price"])

    audit = {
        "raw_trading_days": raw_obs,
        "calendar_business_days": int(len(daily)),
        "interpolated_gap_days": imputed_days,
        "anomalies_repaired": typo_fixes,
    }
    return daily, audit


def engineer_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs 29 strictly historical (zero look-ahead) features exclusively from
    official AGMARKNET columns: Min_Price, Max_Price, Modal_Price, and Price_Date.
    """
    df = daily_df.copy()

    # Calendar and cyclical seasonality features
    df["DayOfWeek"] = df.index.dayofweek
    df["Month"] = df.index.month
    df["Quarter"] = df.index.quarter
    df["DayOfYear"] = df.index.dayofyear
    df["Month_Sin"] = np.sin(2.0 * np.pi * df["Month"] / 12.0)
    df["Month_Cos"] = np.cos(2.0 * np.pi * df["Month"] / 12.0)
    df["DOY_Sin"] = np.sin(2.0 * np.pi * df["DayOfYear"] / 365.25)
    df["DOY_Cos"] = np.cos(2.0 * np.pi * df["DayOfYear"] / 365.25)

    # Autoregressive lagged modal prices
    for lag in [1, 2, 3, 5, 7, 14, 21, 30, 60]:
        df[f"Price_Lag_{lag}"] = df["Modal_Price"].shift(lag)

    # Shifted rolling price averages, volatility, and momentum (strictly t-1 and earlier)
    p_shift = df["Modal_Price"].shift(1)
    df["Roll_Mean_7"] = p_shift.rolling(7).mean()
    df["Roll_Mean_14"] = p_shift.rolling(14).mean()
    df["Roll_Mean_30"] = p_shift.rolling(30).mean()
    df["Roll_Std_7"] = p_shift.rolling(7).std()
    df["Roll_Std_14"] = p_shift.rolling(14).std()
    df["Roll_Std_30"] = p_shift.rolling(30).std()
    df["Momentum_7"] = p_shift - df["Modal_Price"].shift(8)
    df["Momentum_14"] = p_shift - df["Modal_Price"].shift(15)
    df["Momentum_30"] = p_shift - df["Modal_Price"].shift(31)

    # Intraday mandi auction dispersion features (lagged by 1 day)
    spread = df["Max_Price"] - df["Min_Price"]
    df["Spread_Lag1"] = spread.shift(1)
    df["Spread_Ratio_Lag1"] = (spread / np.maximum(df["Modal_Price"], 1.0)).shift(1)
    df["Spread_Roll_Mean_14"] = spread.shift(1).rolling(14).mean()
    df["Mid_Skew_Lag1"] = (((df["Max_Price"] + df["Min_Price"]) / 2.0) - df["Modal_Price"]).shift(1)

    return df.dropna().copy()


def run_statistical_diagnostics(daily_df: pd.DataFrame, audit: Dict[str, int], label: str) -> Dict[str, object]:
    """
    Computes descriptive statistics, Augmented Dickey-Fuller (level & 1st difference),
    KPSS stationarity test, and One-Way ANOVA across calendar quarters.
    """
    s = daily_df["Modal_Price"].dropna()
    s_diff = s.diff().dropna()

    adf_lvl = adfuller(s, autolag="AIC")
    adf_d1 = adfuller(s_diff, autolag="AIC")

    try:
        kpss_stat, kpss_p, _, _ = kpss(s, regression="c", nlags="auto")
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan

    q_groups = [daily_df.loc[daily_df.index.quarter == q, "Modal_Price"].values for q in [1, 2, 3, 4]]
    f_stat, anova_p = stats.f_oneway(*q_groups)

    return {
        "Commodity_Market": label,
        "Raw_Obs": audit["raw_trading_days"],
        "Aligned_Business_Days": audit["calendar_business_days"],
        "Interpolated_Days": audit["interpolated_gap_days"],
        "Anomalies_Fixed": audit["anomalies_repaired"],
        "Min_Price": round(float(s.min()), 2),
        "Max_Price": round(float(s.max()), 2),
        "Mean_Price": round(float(s.mean()), 2),
        "Median_Price": round(float(s.median()), 2),
        "Std_Dev": round(float(s.std()), 2),
        "CV_Pct": round(float(s.std() / s.mean() * 100.0), 2),
        "ADF_Level_Stat": round(float(adf_lvl[0]), 4),
        "ADF_Level_p": round(float(adf_lvl[1]), 4),
        "ADF_Diff1_Stat": round(float(adf_d1[0]), 4),
        "ADF_Diff1_p": float(f"{adf_d1[1]:.4e}"),
        "KPSS_Level_Stat": round(float(kpss_stat), 4),
        "KPSS_Level_p": round(float(kpss_p), 4),
        "Quarterly_ANOVA_F": round(float(f_stat), 4),
        "Quarterly_ANOVA_p": float(f"{anova_p:.4e}"),
    }


def compute_seasonal_indices(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Computes monthly seasonal price indices (100 = multi-year average)."""
    tmp = daily_df.copy()
    tmp["Month"] = tmp.index.month
    m_mean = tmp.groupby("Month")["Modal_Price"].mean()
    overall = tmp["Modal_Price"].mean()
    idx = (m_mean / overall) * 100.0
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return pd.DataFrame({
        "Month_Num": m_mean.index,
        "Month": [names[m - 1] for m in m_mean.index],
        "Avg_Modal_Price": np.round(m_mean.values, 2),
        "Seasonal_Index": np.round(idx.values, 2),
    })
