import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def kpi_heatmap(kpi_df: pd.DataFrame, sku_col='SKU_ID', lag_col='lag', metric='MAPE'):
    pivot = kpi_df.pivot(index=sku_col, columns=lag_col, values=metric)
    fig = px.imshow(pivot, aspect='auto', labels=dict(color=metric), origin='lower')
    fig.update_layout(margin=dict(l=10,r=10,t=30,b=10))
    return fig

def actual_vs_forecast(df, date_col='Date', y_col='y', yhat_col='yhat', title='Actuals vs Forecast'):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[date_col], y=df[y_col], mode='lines+markers', name='Actual'))
    fig.add_trace(go.Scatter(x=df[date_col], y=df[yhat_col], mode='lines+markers', name='Forecast'))
    fig.update_layout(title=title, margin=dict(l=10,r=10,t=30,b=10))
    return fig
