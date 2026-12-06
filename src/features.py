"""Feature table for the 6-hour-ahead PM2.5 forecast (one row per station and hour).

Base features (both XGBoost models): own PM2.5 lags and rolling means, calendar, weather at time t
and its short-term change. Spatial features (Spatial-XGBoost only): spatial lag of neighbours' PM2.5
at several lags, local Moran's I, distance to the nearest station. Everything uses information
available at time t only; the target is PM2.5 at t + horizon.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from spatial import distances, local_moran, project, spatial_lag, weights

OWN_LAGS = [1, 2, 3, 6, 12, 24]
ROLL = [3, 6, 24]
SPATIAL_LAGS = [0, 1, 3, 6]
WEATHER = ["t2m_c", "rh", "sp_hpa", "precip_mm", "wind_speed"]


@dataclass
class Panel:
    times: pd.DatetimeIndex
    ids: np.ndarray            # station ids, column order
    xy: np.ndarray             # n x 2 projected coordinates (metres)
    pm: pd.DataFrame           # T x n
    met: dict                  # name -> T x n DataFrame


def load_panel(df):
    df = df.copy()
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    for c in WEATHER + ["wind_dir"]:               # weather columns can arrive as object dtype with None
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    pm = df.pivot(index="datetime_utc", columns="sensor_id", values="pm25").sort_index()
    ids = pm.columns.to_numpy()
    st = df.drop_duplicates("sensor_id").set_index("sensor_id").loc[ids]
    xy = project(st["lat"].to_numpy(), st["lon"].to_numpy())
    met = {c: df.pivot(index="datetime_utc", columns="sensor_id", values=c).reindex(index=pm.index, columns=ids)
           for c in WEATHER + ["wind_dir"] if c in df.columns}
    return Panel(pm.index, ids, xy, pm, met)


def _long(frame, name):
    s = frame.stack(future_stack=True)
    s.index.names = ["time", "sensor_id"]
    return s.rename(name)


def base_features(panel, horizon=6):
    pm, cols = panel.pm, {}
    for l in OWN_LAGS:
        cols[f"pm_lag{l}"] = pm.shift(l)
    cols["pm_now"] = pm
    for r in ROLL:
        cols[f"pm_roll{r}"] = pm.rolling(r, min_periods=max(2, r // 2)).mean()
    h = panel.times.hour.to_numpy()[:, None] * np.ones((1, pm.shape[1]))
    cols["hour_sin"] = pd.DataFrame(np.sin(2 * np.pi * h / 24), index=pm.index, columns=pm.columns)
    cols["hour_cos"] = pd.DataFrame(np.cos(2 * np.pi * h / 24), index=pm.index, columns=pm.columns)
    cols["dow"] = pd.DataFrame(np.broadcast_to(panel.times.dayofweek.to_numpy()[:, None], pm.shape),
                               index=pm.index, columns=pm.columns)
    cols["month"] = pd.DataFrame(np.broadcast_to(panel.times.month.to_numpy()[:, None], pm.shape),
                                 index=pm.index, columns=pm.columns)
    for name, fr in panel.met.items():
        cols[name] = fr
        if name in ("t2m_c", "rh", "sp_hpa"):
            cols[f"{name}_d3"] = fr - fr.shift(3)
    if "wind_dir" in panel.met:
        rad = np.radians(panel.met["wind_dir"])
        cols["wind_u"] = -panel.met["wind_speed"] * np.sin(rad)
        cols["wind_v"] = -panel.met["wind_speed"] * np.cos(rad)
        cols.pop("wind_dir")
    cols["target"] = pm.shift(-horizon)
    return cols


def build_features(panel, query_ids, src_ids, k=6, horizon=6, spatial=True):
    """Long feature table for `query_ids`, with neighbours drawn from `src_ids` only."""
    q = np.where(np.isin(panel.ids, query_ids))[0]
    s = np.where(np.isin(panel.ids, src_ids))[0]
    cols = base_features(panel, horizon)
    cols = {n: fr.iloc[:, q] for n, fr in cols.items()}
    if spatial:
        d = distances(panel.xy[q], panel.xy[s], panel.ids[q], panel.ids[s])
        w = weights(d, "knn", k=k)
        ys, yq = panel.pm.to_numpy()[:, s], panel.pm.to_numpy()[:, q]
        for l in SPATIAL_LAGS:
            lagged = np.vstack([np.full((l, ys.shape[1]), np.nan), ys[: len(ys) - l]]) if l else ys
            cols[f"sp_lag{l}"] = pd.DataFrame(spatial_lag(lagged, w), index=panel.pm.index, columns=panel.ids[q])
        cols["local_moran"] = pd.DataFrame(local_moran(yq, ys, w), index=panel.pm.index, columns=panel.ids[q])
        nn = np.sort(d, axis=1)[:, 0]
        cols["nn_dist_m"] = pd.DataFrame(np.broadcast_to(nn, yq.shape), index=panel.pm.index, columns=panel.ids[q])
    out = pd.concat([_long(fr, n) for n, fr in cols.items()], axis=1).reset_index()
    return out[out["target"].notna() & out["pm_now"].notna()].reset_index(drop=True)


def feature_names(table):
    base = [c for c in table.columns if c not in ("time", "sensor_id", "target")
            and not c.startswith("sp_lag") and c not in ("local_moran", "nn_dist_m")]
    spatial = [c for c in table.columns if c.startswith("sp_lag") or c in ("local_moran", "nn_dist_m")]
    return base, spatial