import pandas as pd

def load_csv(path_or_buffer) -> pd.DataFrame:
    """Load CSV and return a raw DataFrame (no parsing yet)."""
    return pd.read_csv(path_or_buffer)

def coerce_and_aggregate_monthly(df, date_col, sku_col, sales_col) -> pd.DataFrame:
    """
    Parse dates, sort, aggregate weekly sales to monthly sum per SKU.
    Returns df with columns [date_col, sku_col, 'monthly_sales'] (month-end).
    """
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors='coerce')
    d = d.dropna(subset=[date_col])
    d = d.sort_values([sku_col, date_col])
    d['month'] = d[date_col].dt.to_period('M').dt.to_timestamp('M')
    m = d.groupby(['month', sku_col], as_index=False)[sales_col].sum()
    m = m.rename(columns={'month': date_col, sales_col: 'monthly_sales'})
    return m
