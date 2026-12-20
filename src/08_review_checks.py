"""Extra checks requested by the reviewer (comments C2, C3, C6, C8, C14).

Run from the project folder:   python src/08_review_checks.py
Needs the outputs of steps 04, 05 and 06 (processed parquet, reports/predictions_<city>.parquet,
reports/lisa_stations_<city>.csv) and data/interim/stations_selected_<city>.csv.
Existing reports are NOT overwritten. New files in reports/:
  review_checks_<city>.txt   plain-text summary of everything below
  review_numbers.tex         LaTeX macros; copy it next to article.tex
  fig_lisa_dropped.pdf       Figure 2 with the dropped stations added
  review_k4_<city>.csv, review_humidity_<city>.csv

  --skip_k4   skip the k = 4 forecast (the only slow part: ~ the time of step 06)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist, pdist

from common import ROOT, load_config
from evaluation import paired_station_test, station_metrics
from features import build_features, feature_names, load_panel

LINES = []


def say(msg=""):
    print(msg)
    LINES.append(msg)


def km_xy(lat, lon, lat0, lon0):
    return np.column_stack([(np.asarray(lon) - lon0) * 111.320 * np.cos(np.radians(lat0)),
                            (np.asarray(lat) - lat0) * 110.540])


def nn_stats(xy):
    d = cdist(xy, xy)
    np.fill_diagonal(d, np.inf)
    return np.median(d.min(axis=1)), d.min(axis=1).max(), int((pdist(xy) < 6).sum()), np.median(pdist(xy))


def f(x, nd=3):
    return f"{x:.{nd}f}".replace("-", "$-$")


def pct(x):
    return f"{x:.0%}".replace("%", "\\%")


def pval(p):
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def ci_phrase(r, unit="\\,\\textmu g\\,m$^{-3}$"):
    return (f"{f(r['mean_diff'], 4)}{unit} (95\\% CI {f(r['ci_low'], 4)} to {f(r['ci_high'], 4)}; "
            f"Wilcoxon {pval(r['p'])}; {pct(r['share_stations_improved'])} of stations improve)")


def verdict(r):
    if r["ci_high"] < 0:
        return "the spatial gain remains distinguishable from zero"
    return "the spatial gain is no longer distinguishable from zero"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=None)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--skip_k4", action="store_true")
    ap.add_argument("--rh_max", type=float, default=85.0)
    a = ap.parse_args()
    cfg = load_config()
    city = a.city or cfg["city"]
    rep = ROOT / "reports"
    macros = {}

    proc = pd.read_parquet(ROOT / "data" / "processed" / f"{city}_hourly.parquet")
    panel = load_panel(proc)
    kept = pd.DataFrame({"sensor_id": panel.ids}).merge(
        proc.drop_duplicates("sensor_id")[["sensor_id", "lat", "lon"]], on="sensor_id")
    sel = pd.read_csv(ROOT / "data" / "interim" / f"stations_selected_{city}.csv").drop_duplicates("sensor_id")
    dropped = sel[~sel["sensor_id"].isin(kept["sensor_id"])]
    say(f"[{city}] selected {len(sel)}, kept {len(kept)}, dropped {len(dropped)}")

    # ---- C2 / C3: station spacing before and after quality control, and the map -------------------------
    lat0, lon0 = kept["lat"].mean(), kept["lon"].mean()
    xy_all = km_xy(sel["lat"], sel["lon"], lat0, lon0)
    xy_kept = km_xy(kept["lat"], kept["lon"], lat0, lon0)
    xy_drop = km_xy(dropped["lat"], dropped["lon"], lat0, lon0)
    nn_a, nnmax_a, p6_a, med_a = nn_stats(xy_all)
    nn_k, nnmax_k, p6_k, med_k = nn_stats(xy_kept)
    area_a, area_k = ConvexHull(xy_all).volume, ConvexHull(xy_kept).volume
    say(f"Median nearest-neighbour distance: all {len(sel)} = {nn_a:.1f} km, kept {len(kept)} = {nn_k:.1f} km")
    say(f"Largest nearest-neighbour distance: all = {nnmax_a:.1f} km, kept = {nnmax_k:.1f} km")
    say(f"Median pairwise distance: all = {med_a:.1f} km, kept = {med_k:.1f} km")
    say(f"Pairs closer than 6 km: all = {p6_a}, kept = {p6_k}")
    say(f"Convex-hull area: all = {area_a:.0f} km2, kept = {area_k:.0f} km2")
    dk = cdist(xy_drop, xy_kept).min(axis=1)
    say(f"Dropped stations: median distance to the nearest kept station = {np.median(dk):.1f} km")
    macros["NNall"], macros["NNkept"] = f"{nn_a:.1f}", f"{nn_k:.1f}"
    macros["PairsSixAll"], macros["PairsSixKept"] = str(p6_a), str(p6_k)
    macros["MedPairKept"] = f"{med_k:.0f}"
    macros["HullAll"], macros["HullKept"] = f"{area_a:.0f}", f"{area_k:.0f}"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lisa = pd.read_csv(rep / f"lisa_stations_{city}.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    sc = ax.scatter(lisa["x_m"] / 1000, lisa["y_m"] / 1000, c=lisa["mean_pm25"], cmap="Blues", vmin=1.5, vmax=8,
                    s=34, edgecolor="#555555", linewidth=0.5, zorder=3, label=f"kept ({len(kept)})")
    ax.scatter(xy_drop[:, 0], xy_drop[:, 1], marker="x", s=28, color="#B5330F", linewidth=1.1, zorder=4,
               label=f"removed by quality control ({len(dropped)})")
    sig = lisa[lisa["p_sim"] < 0.05]
    ax.scatter(sig["x_m"] / 1000, sig["y_m"] / 1000, s=150, facecolor="none", edgecolor="#B5330F", linewidth=1.4, zorder=2)
    ax.set_xlim(-32, 32)
    ax.set_ylim(-32, 32)
    ax.set_aspect("equal")
    ax.set_xlabel("East-west (km from centre)", fontsize=7)
    ax.set_ylabel("North-south (km)", fontsize=7)
    ax.tick_params(labelsize=7)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Mean PM$_{2.5}$ ($\\mu$g m$^{-3}$)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), fontsize=6.5, frameon=False, ncol=1)
    fig.savefig(rep / "fig_lisa_dropped.pdf", bbox_inches="tight")
    say("Saved reports/fig_lisa_dropped.pdf")

    # ---- C8: Moran's I on raw values versus mean-centred values, and on station means ---------------
    import esda
    import libpysal
    from spatial import distances, weights
    ids, xy = panel.ids, panel.xy
    w6 = weights(distances(xy, xy, ids, ids), "knn", k=6)
    sc05 = __import__("importlib").import_module("05_spatial_analysis")
    Y = panel.pm.to_numpy()
    raw_I = np.array([sc05.global_I(r, w6) for r in Y])
    cen_I = np.array([sc05.global_I(r - np.nanmean(r), w6) for r in Y])
    rel_I = np.array([sc05.global_I(r / np.nanmean(r), w6) for r in Y])
    say(f"Mean hourly Moran's I, 6-NN: raw values {np.nanmean(raw_I):.4f}, minus hourly city mean {np.nanmean(cen_I):.4f}, "
        f"divided by hourly city mean {np.nanmean(rel_I):.4f}; max |raw - centred| = {np.nanmax(np.abs(raw_I - cen_I)):.2e}")
    means = np.nanmean(Y, axis=0)
    m = esda.Moran(means, sc05.to_pysal(w6), permutations=999)
    say(f"Global Moran's I of the 24 station means (6-NN): I = {m.I:.3f}, expected {m.EI:.3f}, permutation p = {m.p_sim:.3f}")
    macros["MoranRaw"], macros["MoranCentred"] = f(np.nanmean(raw_I)), f(np.nanmean(cen_I))
    macros["MoranMeansI"], macros["MoranMeansP"] = f(m.I), f"{m.p_sim:.3f}"

    # ---- C14: humidity sensitivity, using the saved forward-chaining predictions ----------------------
    pred = pd.read_parquet(rep / f"predictions_{city}.parquet")
    rh = proc[["datetime_utc", "sensor_id", "rh"]].rename(columns={"datetime_utc": "time"})
    pred["time"] = pd.to_datetime(pred["time"], utc=True)
    p2 = pred.merge(rh, on=["time", "sensor_id"], how="left")
    rh_t = rh.assign(time=rh["time"] - pd.Timedelta(hours=6)).rename(columns={"rh": "rh_target"})
    p2 = p2.merge(rh_t, on=["time", "sensor_id"], how="left")
    dry = p2[(p2["rh"] <= a.rh_max) & (p2["rh_target"] <= a.rh_max)]
    share_out = 1 - len(dry) / len(p2)
    say(f"Humidity: {share_out:.1%} of test station-hours have RH > {a.rh_max:.0f}% at forecast origin or target hour")
    sm = station_metrics(dry, ["persistence", "xgb_base", "xgb_spatial"])
    piv = {mm: sm[sm["model"] == mm].set_index("sensor_id") for mm in ("xgb_spatial", "xgb_base")}
    rh_res = {mt: paired_station_test(piv["xgb_spatial"][mt].to_numpy(), piv["xgb_base"][mt].to_numpy())
              for mt in ("mae", "rmse")}
    pd.DataFrame(rh_res).T.to_csv(rep / f"review_humidity_{city}.csv")
    say("Spatial minus base, hours with RH <= %.0f%%:" % a.rh_max)
    for mt, r in rh_res.items():
        say(f"  {mt}: diff {r['mean_diff']:.4f} CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}] p = {r['p']:.4f} "
            f"improved {r['share_stations_improved']:.0%}")
    r = rh_res["mae"]
    macros["RHshare"] = pct(share_out)
    macros["RHsentence"] = (f"Excluding the {pct(share_out)} of test station-hours with relative humidity above "
                            f"{a.rh_max:.0f}\\% at the forecast origin or target hour, the MAE difference is "
                            f"{ci_phrase(r)}; {verdict(r)}.")

    # ---- C6: spatial lag with k = 4 neighbours ---------------------------------------------------------
    if not a.skip_k4:
        from tuning import make_xgb, tune_xgb
        H, folds = 6, 4
        tab = build_features(panel, panel.ids, panel.ids, k=4, horizon=H, spatial=True)
        base, spatial = feature_names(tab)
        full = base + spatial
        times = np.sort(tab["time"].unique())
        gap = pd.Timedelta(hours=H)
        edges = [times[int(len(times) * (0.5 + 0.5 * i / folds))] for i in range(folds)] + [times[-1] + pd.Timedelta(hours=1)]
        tr0 = tab[tab["time"] < edges[0] - gap]
        cut = tr0["time"].quantile(0.8)
        itr, iva = tr0[tr0["time"] < cut - gap], tr0[tr0["time"] >= cut]
        best = tune_xgb(itr[full], itr["target"], iva[full], iva["target"], a.trials)
        parts = []
        for fo in range(folds):
            tr = tab[tab["time"] < edges[fo] - gap]
            te = tab[(tab["time"] >= edges[fo]) & (tab["time"] < edges[fo + 1])].copy()
            te["xgb_spatial_k4"] = make_xgb(best).fit(tr[full], tr["target"]).predict(te[full])
            parts.append(te[["time", "sensor_id", "xgb_spatial_k4"]])
            print(f"  k=4 fold {fo} done")
        k4 = pd.concat(parts)
        k4["time"] = pd.to_datetime(k4["time"], utc=True)
        p3 = pred.merge(k4, on=["time", "sensor_id"], how="inner")
        say(f"k=4 forecast: {len(p3):,} of {len(pred):,} test rows matched to the saved predictions")
        p3 = p3.assign(xgb_spatial_k4=p3["xgb_spatial_k4"])
        sm4 = station_metrics(p3, ["persistence", "xgb_base", "xgb_spatial", "xgb_spatial_k4"])
        pv = {mm: sm4[sm4["model"] == mm].set_index("sensor_id") for mm in ("xgb_spatial_k4", "xgb_base", "xgb_spatial")}
        over = {mm: (p3[mm] - p3["y"]).abs().mean() for mm in ("persistence", "xgb_base", "xgb_spatial", "xgb_spatial_k4")}
        say("Overall MAE: " + ", ".join(f"{k_} {v:.4f}" for k_, v in over.items()))
        r4 = paired_station_test(pv["xgb_spatial_k4"]["mae"].to_numpy(), pv["xgb_base"]["mae"].to_numpy())
        say(f"k=4 minus base (per-station MAE): diff {r4['mean_diff']:.4f} CI [{r4['ci_low']:.4f}, {r4['ci_high']:.4f}] "
            f"p = {r4['p']:.4f} improved {r4['share_stations_improved']:.0%}")
        pd.DataFrame([{"k": 4, **r4}]).to_csv(rep / f"review_k4_{city}.csv", index=False)
        macros["Kfoursentence"] = (f"As a sensitivity check, the spatial lag was rebuilt with $k=4$ neighbours, the weighting "
                                   f"with the strongest autocorrelation (same tuning budget): the MAE difference to the "
                                   f"non-spatial model is {ci_phrase(r4)}, against $-0.0119$ for $k=6$; "
                                   f"{verdict(r4)}.")
    with open(rep / "review_numbers.tex", "w", encoding="utf-8") as fh:
        for k_, v in macros.items():
            fh.write(f"\\newcommand{{\\{k_}}}{{{v}}}\n")
    with open(rep / f"review_checks_{city}.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    say("Saved reports/review_numbers.tex and reports/review_checks_%s.txt" % city)


if __name__ == "__main__":
    main()
