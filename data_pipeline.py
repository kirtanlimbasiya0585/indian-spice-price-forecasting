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
