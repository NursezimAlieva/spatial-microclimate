"""Diagnostic: do nearby stations move together? Correlation of hourly PM2.5 vs distance."""
import numpy as np
import pandas as pd

from common import ROOT, load_config
from features import load_panel
from spatial import distances

cfg = load_config()
city = cfg["city"]
p = load_panel(pd.read_parquet(ROOT / "data" / "processed" / f"{city}_hourly.parquet"))
Y = p.pm
A = Y.sub(Y.mean(axis=1), axis=0)                    # anomaly = station minus city-wide mean of that hour
d = distances(p.xy, p.xy)
iu = np.triu_indices(len(p.ids), 1)
df = pd.DataFrame({"dist_km": d[iu] / 1000,
                   "corr_raw": Y.corr(min_periods=2000).to_numpy()[iu],
                   "corr_anomaly": A.corr(min_periods=2000).to_numpy()[iu]})
df["distance"] = pd.cut(df["dist_km"], [0, 3, 6, 10, 20, 60])
print(f"stations: {Y.shape[1]}, median PM2.5 {np.nanmedian(Y.to_numpy()):.1f}, "
      f"mean {np.nanmean(Y.to_numpy()):.1f} ug/m3")
print(df.groupby("distance", observed=True)[["corr_raw", "corr_anomaly"]].mean().round(3)
      .join(df.groupby("distance", observed=True).size().rename("pairs")))