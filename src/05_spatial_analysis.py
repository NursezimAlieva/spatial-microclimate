"""Weeks 3-4 (RQ1): spatial autocorrelation of PM2.5.

Outputs (reports/):
  moran_hourly_<city>.csv        global Moran's I for every hour (k-NN / band / inverse weights)
  moran_summary_<city>.csv       mean I by weights definition, hour of day, season, pollution level
  moran_daily_perm_<city>.csv    daily-mean field, 999-permutation pseudo p-value
  lisa_stations_<city>.csv       local Moran's I (999 permutations) on each station's mean PM2.5
"""
import argparse

import esda
import libpysal
import numpy as np
import pandas as pd

from common import ROOT, load_config
from features import load_panel
from spatial import distances, weights

SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def to_pysal(w_dense):
    """Dense row-standardised matrix -> libpysal W (for esda permutation tests)."""
    neighbors = {i: list(np.nonzero(row)[0]) for i, row in enumerate(w_dense)}
    weights_ = {i: list(w_dense[i, neighbors[i]]) for i in neighbors}
    w = libpysal.weights.W(neighbors, weights_, silence_warnings=True)
    w.transform = "r"
    return w


def global_I(y, w_dense):
    """Moran's I of one vector (NaN stations dropped; weights re-standardised)."""
    ok = ~np.isnan(y)
    if ok.sum() < 5:
        return np.nan
    wd = w_dense[np.ix_(ok, ok)]
    s = wd.sum(axis=1, keepdims=True)
    wd = np.divide(wd, s, out=np.zeros_like(wd), where=s > 0)
    z = y[ok] - y[ok].mean()
    return (ok.sum() / wd.sum()) * (z @ wd @ z) / (z @ z) if (z @ z) > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=None)
    ap.add_argument("--perms", type=int, default=999)
    a = ap.parse_args()
    cfg = load_config()
    city = a.city or cfg["city"]
    panel = load_panel(pd.read_parquet(ROOT / "data" / "processed" / f"{city}_hourly.parquet"))
    Y, xy, ids = panel.pm.to_numpy(), panel.xy, panel.ids
    d = distances(xy, xy, ids, ids)
    median_nn = np.median(np.sort(d, axis=1)[:, 0])
    schemes = {"knn4": weights(d, "knn", k=4), "knn6": weights(d, "knn", k=6), "knn8": weights(d, "knn", k=8),
               "band": weights(d, "band", band=3 * median_nn), "inverse": weights(d, "inverse")}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    hourly = pd.DataFrame({name: [global_I(row, w) for row in Y] for name, w in schemes.items()}, index=panel.times)
    hourly["network_mean"] = np.nanmean(Y, axis=1)
    hourly.rename_axis("datetime_utc").to_csv(out / f"moran_hourly_{city}.csv")

    h = hourly.copy()
    h["hour"], h["season"] = h.index.hour, [SEASONS[m] for m in h.index.month]
    h["level"] = pd.qcut(h["network_mean"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    rows = [("weights", n, h[n].mean(), h[n].std(), h[n].notna().sum()) for n in schemes]
    for col in ("hour", "season", "level"):
        g = h.groupby(col, observed=True)["knn6"].agg(["mean", "std", "count"])
        rows += [(col, str(i), r["mean"], r["std"], int(r["count"])) for i, r in g.iterrows()]
    pd.DataFrame(rows, columns=["group", "value", "mean_I", "std", "n_hours"]).to_csv(
        out / f"moran_summary_{city}.csv", index=False)

    w6 = to_pysal(schemes["knn6"])
    daily = pd.DataFrame(Y, index=panel.times).resample("D").mean()
    res = []
    for day, row in daily.iterrows():
        v = row.to_numpy()
        if np.isnan(v).any():
            continue
        m = esda.Moran(v, w6, permutations=a.perms)
        res.append((day, m.I, m.EI, m.p_sim))
    pd.DataFrame(res, columns=["date", "I", "expected_I", "p_sim"]).to_csv(out / f"moran_daily_perm_{city}.csv", index=False)

    mean_pm = np.nanmean(Y, axis=0)
    lisa = esda.Moran_Local(mean_pm, w6, permutations=a.perms, seed=1)
    quad = {1: "HH hot spot", 2: "LH outlier", 3: "LL cold spot", 4: "HL outlier"}
    pd.DataFrame({"sensor_id": ids, "mean_pm25": mean_pm, "local_I": lisa.Is, "p_sim": lisa.p_sim,
                  "cluster": [quad[q] if p < 0.05 else "not significant" for q, p in zip(lisa.q, lisa.p_sim)],
                  "x_m": xy[:, 0], "y_m": xy[:, 1]}).to_csv(out / f"lisa_stations_{city}.csv", index=False)
    print(f"[{city}] mean Moran's I per hour (knn6): {hourly['knn6'].mean():.3f}; "
          f"significant days: {np.mean([r[3] < .05 for r in res]):.0%}; reports saved in {out}")


if __name__ == "__main__":
    main()