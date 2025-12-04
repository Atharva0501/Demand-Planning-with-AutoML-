# app.py — Demand Planning (upload → monthly prep → baseline AutoML → KPIs/heatmap)

# --- Make sure we can import from ./src -------------------------------------------------
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# --- Standard libs ----------------------------------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np

# --- Local helpers ----------------------------------------------------------------------
from src.io_utils import load_csv, coerce_and_aggregate_monthly
from src.feature_prep import to_monthly, add_lags, train_test_split_monthly
from src.models_automl import automl_fit_predict
from src.viz import kpi_heatmap, actual_vs_forecast

# ========================================================================================
# Page config & header
# ========================================================================================
st.set_page_config(page_title="Demand Planning — Starter", layout="wide")
st.title("Demand Planning — Data Loader & Monthly Prep")
st.markdown("**1)** Upload the CSV → **2)** Map the columns → **3)** Monthly aggregation → **4)** Train baseline → **5)** KPIs & downloads")

# ========================================================================================
# 1) Upload
# ========================================================================================
file = st.file_uploader("Upload CSV", type=["csv"])
if not file:
    st.info("Upload the sample CSV to continue.")
    st.stop()

# Load once (Streamlit will cache the in-memory file object per rerun)
try:
    raw = load_csv(file)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

st.subheader("Raw preview")
st.dataframe(raw.head(10), use_container_width=True)

# ========================================================================================
# 2) Column mapping (saved to session_state so later sections can reuse)
# ========================================================================================
st.sidebar.header("Column Mapping")
cols = list(raw.columns)

def pick(label, default_name):
    # default index only if it exists; else show first column
    idx = cols.index(default_name) if default_name in cols else 0
    return st.sidebar.selectbox(label, options=cols, index=idx)

date_col  = pick("Date column",  "Date")
sku_col   = pick("SKU column",   "SKU_ID")
sales_col = pick("Sales column", "Weekly_Sales")

# Persist raw & mapping for later blocks (no rereading required)
st.session_state["raw_df"]   = raw
st.session_state["date_col"] = date_col
st.session_state["sku_col"]  = sku_col
st.session_state["sales_col"]= sales_col

# ========================================================================================
# 3) Monthly aggregation (preview + quick KPIs)
# ========================================================================================
# 3) Monthly aggregation (preview + quick KPIs)
# ===============================================================
monthly = coerce_and_aggregate_monthly(
    raw.rename(columns={date_col: "Date", sku_col: "SKU_ID", sales_col: "Weekly_Sales"}),
    date_col="Date",
    sku_col="SKU_ID",
    sales_col="Weekly_Sales",
)

# keep a pristine copy + session hints for the KPI step
st.session_state["monthly"]       = monthly            # used for quick KPIs
st.session_state["monthly_orig"]  = monthly.copy()     # untouched copy
st.session_state["date_std"]      = "Date"             # canonical names after your rename()
st.session_state["sku_std"]       = "SKU_ID"
st.session_state["sales_std"]     = "Weekly_Sales"



left, right = st.columns(2)
with left:
    st.metric("Unique SKUs", value=int(monthly["SKU_ID"].nunique()))
with right:
    min_d = pd.to_datetime(monthly["Date"]).min().date()
    max_d = pd.to_datetime(monthly["Date"]).max().date()
    st.write(f"**Date range:** {min_d} → {max_d}")

st.markdown("---")

# ========================================================================================
# 4) Baseline forecast (AutoML per SKU)
# ========================================================================================
st.header("Baseline Forecast (AutoML)")

with st.expander("Configure & Train", expanded=True):
    lags_text   = st.text_input("Lags to use (months, comma-separated)", "1,3,6,12")
    time_budget = st.slider("AutoML time per SKU (seconds)", 5, 60, 20, step=5)

    # Reuse uploaded df + mapping
    df        = st.session_state.get("raw_df")
    date_col  = st.session_state.get("date_col",  date_col)
    sku_col   = st.session_state.get("sku_col",   sku_col)
    sales_col = st.session_state.get("sales_col", sales_col)

    if df is None:
        st.warning("Please upload a CSV above first.")
        st.stop()

    # Parse lags and persist
    lags = tuple(int(x.strip()) for x in lags_text.split(",") if x.strip())
    st.session_state["lags"] = lags

    # Build features
    # use a different name so we don't clobber the earlier monthly table
    monthly_feat = to_monthly(df, date_col, sku_col, sales_col)
    feat = add_lags(monthly_feat, lags=lags)
    X_tr, X_te = train_test_split_monthly(feat)


    lag_cols = [c for c in feat.columns if c.startswith("lag_")]
    results  = []
    preds_all = []

    skus = sorted(feat["sku"].unique())
    prog = st.progress(0, text="Training AutoML per SKU...")
    for i, sku_v in enumerate(skus, 1):
        tr_s = X_tr[X_tr["sku"] == sku_v]
        te_s = X_te[X_te["sku"] == sku_v]
        if len(tr_s) == 0 or len(te_s) == 0:
            prog.progress(i/len(skus), text=f"Skipping empty split… SKU {sku_v}")
            continue

        y_tr = tr_s["y"].values
        Xtr  = tr_s[lag_cols].values
        Xte  = te_s[lag_cols].values

        # AutoML per SKU (uses flaml under the hood)
        yhat, _ = automl_fit_predict(Xtr, y_tr, Xte, time_budget=time_budget)

        te_s = te_s.copy()
        te_s["yhat"] = yhat
        # normalize date column name so downstream code can rely on 'date'
        if "date" not in te_s.columns and "Date" in te_s.columns:
             te_s = te_s.rename(columns={"Date": "date"})
        preds_all.append(te_s)

        # KPIs on holdout
        y    = te_s["y"].values
        mape = (np.abs(y - yhat) / np.maximum(1e-8, y)).mean() * 100
        mae  = np.abs(y - yhat).mean()
        rmse = np.sqrt(((y - yhat) ** 2).mean())
        results.append({"sku": int(sku_v), "MAPE": float(mape), "MAE": float(mae), "RMSE": float(rmse)})

        prog.progress(i/len(skus), text=f"Training… SKU {sku_v}")

    prog.empty()

    # Persist outputs for later sections
    st.session_state["preds_all"] = preds_all

    if results:
        kpi_df = pd.DataFrame(results).sort_values("MAPE")
        st.session_state["kpi_df"] = kpi_df

        st.subheader("KPIs by SKU")
        st.dataframe(kpi_df, use_container_width=True)

        # Optional: per-SKU detail (actual vs forecast on holdout)
        if preds_all:
            detail = pd.concat(preds_all, ignore_index=True)
            st.subheader("Actuals vs Forecasts (detail)")
            pick_sku = st.selectbox("SKU", sorted(detail["sku"].unique()))
            fig = actual_vs_forecast(
                detail[detail["sku"] == pick_sku].rename(
                    columns={"date":"Date", "y":"Actual", "yhat":"Forecast"}
                ),
                date_col="Date", y_col="Actual", yhat_col="Forecast",
                title=f"SKU {pick_sku} — Actuals vs Forecast"
            )
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No train/test results yet (perhaps no valid split).")

st.markdown("---")

# ========================================================================================
# 5) KPI-by-lag heatmap (true naive baseline on validation months) + Downloads
# ========================================================================================
# 5) KPI-by-lag heatmap (true naive baseline on validation months) + Downloads
# ========================================================================================
st.header("KPI by Lag (MAPE) + Downloads")

# pull everything we need from session
preds_all    = st.session_state.get("preds_all", [])
lags         = tuple(st.session_state.get("lags", ()))
monthly_orig = st.session_state.get("monthly_orig", None)

if preds_all and lags and monthly_orig is not None:

    # --- normalize prediction frames just in case (date/sku/y/yhat) ---
    norm_preds = []
    for df_s in preds_all:
        if df_s is None or len(df_s) == 0:
            continue
        d = df_s.copy()
        # lower-case copy for easy matching
        lc = {c: c.lower() for c in d.columns}
        d = d.rename(columns=lc)

        # fix required columns
        rename_map = {}
        if "sku" not in d.columns and "sku_id" in d.columns:
            rename_map["sku_id"] = "sku"
        if "date" not in d.columns and "Date" in df_s.columns:
            rename_map["Date"] = "date"
        d = d.rename(columns=rename_map)

        # keep only what we need (ignore if missing)
        keep = [c for c in ["sku", "date", "y", "yhat"] if c in d.columns]
        if len(set(["sku", "date"]).intersection(keep)) < 2:
            continue
        norm_preds.append(d[keep].copy())

    preds_all = norm_preds

    # if nothing usable, bail politely
    if not preds_all:
        st.info("No prediction rows were found after normalization. Train the model above and try again.")
        st.markdown("---")
        st.stop()

    # --- Build validation month index per SKU from normalized predictions ---
    val_months_by_sku = {}
    for df_s in preds_all:
        sku_val = int(df_s["sku"].iloc[0])
        val_months_by_sku[sku_val] = pd.to_datetime(df_s["date"]).dt.to_period("M")

    # --- robust sales column resolver on monthly_orig ---
    def _resolve_sales_col(df: pd.DataFrame) -> str:
        # 1) use the standardized name stored earlier if it exists in df
        hint = st.session_state.get("sales_std")
        if hint and hint in df.columns:
            return hint

        # 2) common names (exact case)
        for cand in ["Weekly_Sales", "Sales", "sales", "weekly_sales", "y", "Value", "value"]:
            if cand in df.columns:
                return cand

        # 3) case-insensitive search
        low = {c.lower(): c for c in df.columns}
        for cand in ["weekly_sales", "sales", "y", "value"]:
            if cand in low:
                return low[cand]

        # 4) heuristic: numeric column that is not Date/SKU
        candidates = [c for c in df.columns if c not in ["Date", "date", "SKU_ID", "sku", "DateM"]]
        numeric = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
        return numeric[0] if numeric else None

    # normalize Date/SKU names first, then rename sales -> Weekly_Sales
    date_col = "Date" if "Date" in monthly_orig.columns else ("date" if "date" in monthly_orig.columns else None)
    sku_col  = "SKU_ID" if "SKU_ID" in monthly_orig.columns else ("sku" if "sku" in monthly_orig.columns else None)
    sales_col = _resolve_sales_col(monthly_orig)

    if not date_col or not sku_col or not sales_col:
        st.error(
            "Could not resolve required columns in monthly data.\n\n"
            f"Columns found: {list(monthly_orig.columns)}\n"
            f"Resolved -> date: {date_col}, sku: {sku_col}, sales: {sales_col}"
        )
        st.markdown("---")
        st.stop()

    monthly_std = (
        monthly_orig
        .rename(columns={date_col: "Date", sku_col: "SKU_ID", sales_col: "Weekly_Sales"})
        [["Date", "SKU_ID", "Weekly_Sales"]]
        .copy()
    )
    monthly_std["DateM"] = pd.to_datetime(monthly_std["Date"]).dt.to_period("M")

    # --- compute true naive baseline MAPE per lag on those validation months ---
    rows = []
    for sku_val, vmonths in val_months_by_sku.items():
        hist = (
            monthly_std[monthly_std["SKU_ID"] == sku_val]
            .sort_values("Date")
            .copy()
        )
        for L in lags:
            # naive forecast = shifted actuals by L months
            hist["Forecast"] = hist["Weekly_Sales"].shift(L)

            # evaluate only on the validation months
            m_eval = hist[hist["DateM"].isin(vmonths)].dropna(subset=["Forecast"])
            if len(m_eval) == 0:
                continue

            y    = m_eval["Weekly_Sales"].values
            yhat = m_eval["Forecast"].values
            mape = (np.abs(y - yhat) / np.maximum(1e-8, y)).mean() * 100.0
            rows.append({"SKU_ID": int(sku_val), "lag": int(L), "MAPE": float(mape)})

    kpi_by_lag = pd.DataFrame(rows)

    if not kpi_by_lag.empty:
        st.subheader("MAPE vs Lag (per SKU)")
        fig = kpi_heatmap(kpi_by_lag, sku_col="SKU_ID", lag_col="lag", metric="MAPE")
        st.plotly_chart(fig, use_container_width=True)

        # ---------------- Downloads ----------------
        st.markdown("### Downloads")
        st.download_button(
            "Download KPI table (CSV)",
            kpi_by_lag.to_csv(index=False).encode(),
            file_name="kpis_by_sku_lag.csv",
            mime="text/csv",
        )

        # predictions download
        comb = pd.concat(preds_all, ignore_index=True)
        # ensure exports are capitalized nicely
        out = comb.rename(columns={"date": "Date", "y": "Actual", "yhat": "Forecast", "sku": "SKU_ID"})
        st.download_button(
            "Download all forecast rows (CSV)",
            out.to_csv(index=False).encode(),
            file_name="forecast_results.csv",
            mime="text/csv",
        )
    else:
        st.info("No KPI rows to display (no overlap between validation months and monthly history).")

else:
    st.info("Train the model above to populate predictions & lags.")
st.markdown("---")



# ========================================================================================
# 6) Download monthly aggregate
# ========================================================================================
@st.cache_data
def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()

st.subheader("Download monthly aggregate")
st.download_button(
    "Download monthly data (CSV)",
    data=_csv_bytes(st.session_state["monthly"]),
    file_name="monthly_aggregate.csv",
    mime="text/csv",
)
