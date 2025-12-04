# src/models_automl.py
from flaml.automl import AutoML
import numpy as np

def automl_fit_predict(X_tr, y_tr, X_te, time_budget=20):
    """
    Train a lightweight AutoML regressor and return predictions for X_te.
    Uses only sklearn-backed learners that are supported by FLAML for regression.
    """
    automl = AutoML()

    # Safe, regression-only, sklearn learners
    safe_reg_learners = ["rf", "extra_tree", "histgb", "kneighbor"]

    settings = {
        "task": "regression",
        "metric": "mape",              # same KPI you display
        "time_budget": max(5, int(time_budget)),  # guard small values
        "estimator_list": safe_reg_learners,
        "log_file_name": None,
        "seed": 42,
        "verbose": 0,
    }

    # FLAML expects 1-D y
    y_tr = np.asarray(y_tr).ravel()

    automl.fit(X_train=X_tr, y_train=y_tr, **settings)
    yhat = automl.predict(X_te)
    return yhat, automl
