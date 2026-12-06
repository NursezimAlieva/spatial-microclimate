"""Diagnostic: per-station summary to spot broken sensors and spikes."""
import numpy as np
import pandas as pd

from common import ROOT, load_config

cfg = load_config()
city = cfg["city"]
df = pd.read_parquet(ROOT / "data" / "processed" / f"{city}_hourly.parquet")
Y = df.pivot(index="datetime_utc", columns="sensor_id", values="pm25")
med = Y.median(axis=1)                               # robust city-wide level of each hour
s = pd.DataFrame({
    "median": Y.median(), "mean": Y.mean(), "p99": Y.quantile(0.99), "max": Y.max(),
    "pct_below_1": (Y < 1).mean() * 100, "pct_above_100": (Y > 100).mean() * 100,
    "corr_with_median": Y.apply(lambda c: c.corr(med)),
}).round(2).sort_values("mean")
pd.set_option("display.width", 200)
print(s.to_string())
print("\nhours where the city MEAN exceeds 3x the city MEDIAN:",
      int((Y.mean(axis=1) > 3 * med).sum()), "of", len(Y))