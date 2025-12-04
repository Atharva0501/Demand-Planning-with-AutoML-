import numpy as np
import pandas as pd

def mae(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    return np.mean(np.abs(y - yhat))

def mape(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    mask = y != 0
    if not mask.any(): return np.nan
    return np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100.0

def smape(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    denom = (np.abs(y) + np.abs(yhat))
    mask = denom != 0
    if not mask.any(): return np.nan
    return np.mean(2.0 * np.abs(y[mask]-yhat[mask]) / denom[mask]) * 100.0

def wape(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    denom = np.sum(np.abs(y))
    if denom == 0: return np.nan
    return np.sum(np.abs(y - yhat)) / denom * 100.0

def bias(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    return np.mean(y - yhat)
