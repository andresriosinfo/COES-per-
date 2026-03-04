
import json
import numpy as np
import pandas as pd

def load_model(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        model = json.load(f)
    model["meta"]["t0"] = pd.to_datetime(model["meta"]["t0_iso"])
    model["beta"] = np.array(model["beta"], dtype=float)
    return model

def _design_matrix(t_hours, Kd, Kw, T_day, T_week):
    cols = [np.ones_like(t_hours, dtype=float)]
    w_d = 2*np.pi / T_day
    w_w = 2*np.pi / T_week
    for k in range(1, Kd+1):
        cols.append(np.cos(k*w_d*t_hours))
        cols.append(np.sin(k*w_d*t_hours))
    for k in range(1, Kw+1):
        cols.append(np.cos(k*w_w*t_hours))
        cols.append(np.sin(k*w_w*t_hours))
    return np.column_stack(cols)

def predict_from_datetimes(datetimes, model):
    """datetimes: array-like of pandas Timestamps or datetime64
       model: dict returned by load_model"""
    t0 = model["meta"]["t0"]
    Kd = model["meta"]["Kd"]
    Kw = model["meta"]["Kw"]
    T_day = model["meta"]["T_day_hours"]
    T_week = model["meta"]["T_week_hours"]
    beta = model["beta"]
    dt = pd.to_datetime(pd.Series(datetimes))
    t_hours = (dt - t0).dt.total_seconds().to_numpy() / 3600.0
    X = _design_matrix(t_hours, Kd, Kw, T_day, T_week)
    yhat = X @ beta
    return pd.DataFrame({"fecha": dt, "yhat": yhat})
