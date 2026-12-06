"""Weeks 5-8 (main question): Spatial-XGBoost versus non-spatial XGBoost, forward-chaining validation.

Test region = last half of the period, cut into `folds` consecutive blocks. Each fold trains on ALL data
before the block minus a gap equal to the forecast horizon (expanding window), so no target information
leaks. Hyperparameters are tuned once on the first fold's training data (time-ordered inner validation),
identical budget for both XGBoost models.
Outputs (reports/): forecast_metrics_<city>.csv, station_metrics_<city>.csv, stat_tests_<city>.csv,
                    predictions_<city>.parquet
"""
import argparse

import numpy as np
import pandas as pd

from common import ROOT, load_config
from evaluation import (diebold_mariano, holm, overall_metrics, paired_station_test, station_metrics)
from features import build_features, feature_names, load_panel
from tuning import make_ridge, make_xgb, tune_xgb

MODELS = ["persistence", "ridge", "xgb_base", "xgb_spatial"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=None)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--k", type=int, default=6, help="neighbours for the spatial lag")
    a = ap.parse_args()
    cfg = load_config()
    city, H = a.city or cfg["city"], a.horizon
    panel = load_panel(pd.read_parquet(ROOT / "data" / "processed" / f"{city}_hourly.parquet"))
    tab = build_features(panel, panel.ids, panel.ids, k=a.k, horizon=H, spatial=True)
    base, spatial = feature_names(tab)
    full = base + spatial
    print(f"[{city}] {len(tab):,} rows, {len(base)} base + {len(spatial)} spatial features")

    times = np.sort(tab["time"].unique())
    gap = pd.Timedelta(hours=H)
    edges = [times[int(len(times) * (0.5 + 0.5 * i / a.folds))] for i in range(a.folds)] + [times[-1] + pd.Timedelta(hours=1)]

    # tuning on the first fold's training data: last 20% of it is the inner validation block
    tr0 = tab[tab["time"] < edges[0] - gap]
    cut = tr0["time"].quantile(0.8)
    inner_tr, inner_val = tr0[tr0["time"] < cut - gap], tr0[tr0["time"] >= cut]
    best = {}
    for name, cols in (("xgb_base", base), ("xgb_spatial", full)):
        best[name] = tune_xgb(inner_tr[cols], inner_tr["target"], inner_val[cols], inner_val["target"], a.trials)
        print(f"  tuned {name}: {best[name]}")

    parts = []
    for f in range(a.folds):
        tr = tab[tab["time"] < edges[f] - gap]
        te = tab[(tab["time"] >= edges[f]) & (tab["time"] < edges[f + 1])].copy()
        te = te.rename(columns={"target": "y"})
        te["fold"], te["thr"] = f, tr["target"].quantile(0.9)  # anomaly threshold from training data only
        te["persistence"] = te["pm_now"]
        te["ridge"] = make_ridge().fit(tr[base], tr["target"]).predict(te[base])
        te["xgb_base"] = make_xgb(best["xgb_base"]).fit(tr[base], tr["target"]).predict(te[base])
        te["xgb_spatial"] = make_xgb(best["xgb_spatial"]).fit(tr[full], tr["target"]).predict(te[full])
        parts.append(te[["time", "sensor_id", "fold", "y", "thr"] + MODELS])
        print(f"  fold {f}: train {len(tr):,} / test {len(te):,}")
    pred = pd.concat(parts, ignore_index=True)

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    pred.to_parquet(out / f"predictions_{city}.parquet", index=False)
    sm = station_metrics(pred, MODELS)
    sm.to_csv(out / f"station_metrics_{city}.csv", index=False)
    mae_p = (pred["persistence"] - pred["y"]).abs().mean()
    om = overall_metrics(pred, MODELS, mae_p)
    om.to_csv(out / f"forecast_metrics_{city}.csv", index=False)
    print(om.round(3).to_string(index=False))

    piv = {m: sm[sm["model"] == m].set_index("sensor_id") for m in ("xgb_spatial", "xgb_base")}
    tests = []
    for metric in ("mae", "rmse", "anom_mae"):
        r = paired_station_test(piv["xgb_spatial"][metric].to_numpy(), piv["xgb_base"][metric].to_numpy())
        tests.append({"test": f"Wilcoxon per-station {metric} (spatial - base)", **r})
    e = pred.assign(es=pred["xgb_spatial"] - pred["y"], eb=pred["xgb_base"] - pred["y"]).groupby("time")[["es", "eb"]].mean()
    tests.append({"test": "Diebold-Mariano on network-mean |error|", **diebold_mariano(e["es"], e["eb"], h=H)})
    tt = pd.DataFrame(tests)
    tt["p_holm"] = holm(tt["p"])
    tt.to_csv(out / f"stat_tests_{city}.csv", index=False)
    print(tt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()