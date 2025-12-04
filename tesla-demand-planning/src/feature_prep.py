# src/feature_prep.py
import pandas as pd
import numpy as np

def to_monthly(df: pd.DataFrame, date_col: str, sku_col: str, sales_col: str) -> pd.DataFrame:
    """
    Coerce the raw weekly data to monthly aggregates.
    Returns columns: ['SKU_ID','Date','sales','month_end']
    where 'Date' is the month-end timestamp used downstream.
    """
    d = df.copy()
    # ensure datetime and sku/sales types
    d[date_col] = pd.to_datetime(d[date_col])
    d[sku_col] = d[sku_col].astype(int)
    d[sales_col] = pd.to_numeric(d[sales_col], errors="coerce")

    # month-end key
    d["month_end"] = d[date_col] + pd.offsets.MonthEnd(0)

    # aggregate to monthly per SKU
    m = (
        d.groupby([sku_col, "month_end"], as_index=False)[sales_col]
         .sum()
         .rename(columns={sku_col: "SKU_ID", sales_col: "sales"})
    )

    # app expects a 'Date' column as the month axis
    m = m.rename(columns={"month_end": "Date"})
    # keep a duplicate month_end if downstream code wants it
    m["month_end"] = m["Date"]
    return m[["SKU_ID", "Date", "sales", "month_end"]]


def add_lags(monthly: pd.DataFrame, lags: tuple[int, ...]) -> pd.DataFrame:
    """
    For each SKU, create lag features: lag_1, lag_3, ... (in months)
    Also provide a target column 'y' = current month's sales.
    Input columns required: ['SKU_ID','Date','sales'].
    """
    m = monthly.sort_values(["SKU_ID", "Date"]).copy()
    # target
    m["y"] = m["sales"]

    # build lag features per-SKU
    for L in lags:
        m[f"lag_{L}"] = (
            m.groupby("SKU_ID", group_keys=False)["sales"]
             .shift(L)
        )

    # drop rows where we’re missing any requested lag
    lag_cols = [f"lag_{L}" for L in lags]
    feat = m.dropna(subset=lag_cols).reset_index(drop=True)
    # keep a simple 'sku' alias used in the app code
    feat["sku"] = feat["SKU_ID"].astype(int)
    return feat


def train_test_split_monthly(
    feat: pd.DataFrame,
    test_start: str = "2024-01-01",
    test_end: str   = "2024-06-30",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into train / test by calendar date range.
    Returns X_tr, X_te with at least:
      ['sku','Date','y', 'lag_*'...]
    """
    f = feat.copy()
    f["Date"] = pd.to_datetime(f["Date"])

    te_mask = (f["Date"] >= pd.to_datetime(test_start)) & (f["Date"] <= pd.to_datetime(test_end))
    X_te = f.loc[te_mask].reset_index(drop=True)
    X_tr = f.loc[~te_mask].reset_index(drop=True)

    # Ensure expected columns exist even if empty
    if X_tr.empty:
        X_tr = f.iloc[0:0].copy()
    if X_te.empty:
        X_te = f.iloc[0:0].copy()

    return X_tr, X_te

