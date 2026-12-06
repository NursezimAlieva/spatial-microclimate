"""Synthetic PM2.5 + weather panel to test the pipeline WITHOUT real data.

NOT scientific data: a spatially correlated AR(1) field plus local noise, only to prove the code runs.
Writes data/processed/synthetic_hourly.parquet in the same format as 04_build_dataset.py.
"""
import numpy as np
import pandas as pd

from common import ROOT

rng = np.random.default_rng(42)
n, T = 30, 24 * 200
lat = 48.75 + rng.uniform(-0.09, 0.09, n)
lon = 9.18 + rng.uniform(-0.13, 0.13, n)
xy = np.column_stack([(lon - lon.mean()) * 74_000, (lat - lat.mean()) * 110_540])
d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
L = np.linalg.cholesky(np.exp(-d / 5000) + 1e-6 * np.eye(n))
s = np.zeros((T, n))
for t in range(1, T):
    s[t] = 0.93 * s[t - 1] + 3.0 * L @ rng.standard_normal(n)
times = pd.date_range("2025-01-01", periods=T, freq="h", tz="UTC")
hour = times.hour.to_numpy()[:, None]
base = 15 + 6 * np.sin(2 * np.pi * (hour - 7) / 24) + 8 * np.sin(2 * np.pi * np.arange(T)[:, None] / (24 * 60))
pm = np.clip(base + s + rng.normal(0, 2.0, (T, n)), 0.5, None)
pm[rng.random((T, n)) < 0.03] = np.nan
rows = []
for j in range(n):
    rows.append(pd.DataFrame({
        "datetime_utc": times, "sensor_id": 1000 + j, "pm25": pm[:, j], "lat": lat[j], "lon": lon[j],
        "t2m_c": 8 + 10 * np.sin(2 * np.pi * np.arange(T) / (24 * 365)) + 4 * np.sin(2 * np.pi * (hour[:, 0] - 14) / 24),
        "rh": np.clip(70 - 15 * np.sin(2 * np.pi * (hour[:, 0] - 14) / 24) + rng.normal(0, 5, T), 20, 100),
        "sp_hpa": 1010 + rng.normal(0, 4, T).cumsum() * 0.05,
        "precip_mm": np.where(rng.random(T) < 0.05, rng.exponential(1.0, T), 0.0),
        "wind_speed": np.abs(rng.normal(3, 1.5, T)), "wind_dir": rng.uniform(0, 360, T)}))
out = pd.concat(rows, ignore_index=True)
path = ROOT / "data" / "processed" / "synthetic_hourly.parquet"
out.to_parquet(path, index=False)
print(f"Synthetic panel: {n} stations x {T} hours -> {path}")
