"""RQ3: do spatial features help at stations the model has never seen?

Stations are split into spatial blocks (k-means on coordinates). For each block: train on the OTHER
stations before a time cutoff, test on the held-out block AFTER the cutoff plus a gap. Spatial lags of
held-out stations use training stations only, so no information from the held-out block leaks in
(leave-location-and-time-out, stricter than random CV).
Outputs (reports/): spatial_cv_metrics_<city>.csv, spatial_cv_tests_<city>.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from common import ROOT, load_config
from evaluation import holm, paired_station_test, station_metrics
from features import build_features, feature_names, load_panel
from tuning import make_xgb, tune_xgb

MODELS = ["persistence", "xgb_base", "xgb_spatial"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=None)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--test_share", type=float, default=0.3, help="last share of the period is the test period")
    a = ap.parse_args()
    cfg = load_config()
    city, H = a.city or cfg["city"], a.horizon
    panel = load_panel(pd.read_parquet(ROOT / "data" / "processed" / f"{city}_hourly.parquet"))
    blocks = KMeans(a.blocks, n_init=10, random_state=0).fit_predict(panel.xy)
    cutoff = panel.times[int(len(panel.times) * (1 - a.test_share))]
    gap = pd.Timedelta(hours=H)
    parts = []
    for b in range(a.blocks):
        test_ids, train_ids = panel.ids[blocks == b], panel.ids[blocks != b]
        tr = build_features(panel, train_ids, train_ids, k=a.k, horizon=H)
        te = build_features(panel, test_ids, train_ids, k=a.k, horizon=H)  # neighbours from training stations only
        base, spatial = feature_names(tr)
        full = base + spatial
        tr = tr[tr["time"] < cutoff - gap]
        te = te[te["time"] >= cutoff].rename(columns={"target": "y"})
        cut = tr["time"].quantile(0.8)
        itr, iva = tr[tr["time"] < cut - gap], tr[tr["time"] >= cut]
        te["fold"], te["thr"], te["persistence"] = b, tr["target"].quantile(0.9), te["pm_now"]
        for name, cols in (("xgb_base", base), ("xgb_spatial", full)):
            best = tune_xgb(itr[cols], itr["target"], iva[cols], iva["target"], a.trials)
            te[name] = make_xgb(best).fit(tr[cols], tr["target"]).predict(te[cols])
        parts.append(te[["time", "sensor_id", "fold", "y", "thr"] + MODELS])
        print(f"  block {b}: {len(test_ids)} held-out stations, test rows {len(te):,}")
    pred = pd.concat(parts, ignore_index=True)

    sm = station_metrics(pred, MODELS)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    summary = sm.groupby("model")[["mae", "rmse", "anom_mae"]].mean().round(3)
    summary.to_csv(out / f"spatial_cv_metrics_{city}.csv")
    print(summary.to_string())
    piv = {m: sm[sm["model"] == m].set_index("sensor_id") for m in ("xgb_spatial", "xgb_base")}
    tests = pd.DataFrame([{"test": f"Wilcoxon unseen-station {m} (spatial - base)",
                           **paired_station_test(piv["xgb_spatial"][m].to_numpy(), piv["xgb_base"][m].to_numpy())}
                          for m in ("mae", "rmse", "anom_mae")])
    tests["p_holm"] = holm(tests["p"])
    tests.to_csv(out / f"spatial_cv_tests_{city}.csv", index=False)
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()