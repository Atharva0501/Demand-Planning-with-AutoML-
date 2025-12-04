import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def ets_forecast(history: pd.Series, horizon: int = 1):
    """
    Fit a small ETS model on history and forecast `horizon` steps ahead (horizon=1 for month m).
    Uses additive trend and seasonality=12 if enough data.
    """
    if len(history) < 14:
        # naive fallback
        return pd.Series([history.iloc[-1]] * horizon)
    model = ExponentialSmoothing(history, trend='add', seasonal='add', seasonal_periods=12)
    fit = model.fit(optimized=True)
    fcast = fit.forecast(horizon)
    return pd.Series(fcast)
