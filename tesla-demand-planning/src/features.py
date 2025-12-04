import pandas as pd

def make_lag_features(df_m: pd.DataFrame, sku_col: str, date_col: str, target_col: str,
                      max_lag: int = 12, roll = (3,6)) -> pd.DataFrame:
    """
    Create lag_k and rolling mean features on monthly data per SKU.
    Returns a DataFrame with added feature columns.
    """
    g = df_m.copy().sort_values([sku_col, date_col])
    for L in range(1, max_lag+1):
        g[f'lag_{L}'] = g.groupby(sku_col)[target_col].shift(L)
    for r in roll:
        g[f'rollmean_{r}'] = g.groupby(sku_col)[target_col].shift(1).rolling(r, min_periods=1).mean()
    g['month_num'] = g[date_col].dt.month
    return g
