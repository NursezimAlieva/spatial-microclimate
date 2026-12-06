"""Metrics and statistical tests shared by the forecasting scripts."""
import numpy as np
import pandas as pd
from scipy import stats


def f1_exceed(y, pred, thr):
    t, p = y >= thr, pred >= thr
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan


def station_metrics(pred, models, thr_col="thr"):
    """Per-station MAE, RMSE and anomaly MAE for every model. pred has y, thr, sensor_id and one column per model."""
    rows = []
    for sid, g in pred.groupby("sensor_id"):
        anom = g[g["y"] >= g[thr_col]]
        for m in models:
            e = g[m] - g["y"]
            rows.append({"sensor_id": sid, "model": m, "mae": e.abs().mean(), "rmse": np.sqrt((e ** 2).mean()),
                         "anom_mae": (anom[m] - anom["y"]).abs().mean() if len(anom) else np.nan, "n": len(g)})
    return pd.DataFrame(rows)


def overall_metrics(pred, models, mae_persistence):
    rows = []
    for m in models:
        e = pred[m] - pred["y"]
        anom = pred["y"] >= pred["thr"]
        f1 = np.nanmean([f1_exceed(g["y"].to_numpy(), g[m].to_numpy(), g["thr"].iloc[0]) for _, g in pred.groupby("fold")])
        rows.append({"model": m, "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "skill_vs_persistence": 1 - e.abs().mean() / mae_persistence,
                     "anomaly_MAE": e[anom].abs().mean(), "F1_exceedance": f1, "n": len(pred)})
    return pd.DataFrame(rows)


def bootstrap_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def paired_station_test(a, b):
    """Paired comparison of per-station metrics a (spatial) vs b (baseline); negative diff = spatial better."""
    ok = ~(np.isnan(a) | np.isnan(b))
    diff = (np.asarray(a) - np.asarray(b))[ok]
    if len(diff) < 6 or np.allclose(diff, 0):
        return dict(n=len(diff), mean_diff=float(diff.mean()) if len(diff) else np.nan, p=np.nan)
    w = stats.wilcoxon(diff, alternative="less")  # H1: spatial error lower
    lo, hi = bootstrap_ci(diff)
    # matched-pairs rank-biserial correlation: (R+ - R-) / (R+ + R-)
    ranks = stats.rankdata(np.abs(diff))
    rb = (ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum()
    return dict(n=len(diff), mean_diff=float(diff.mean()), ci_low=lo, ci_high=hi, p=float(w.pvalue),
                rank_biserial=float(rb), share_stations_improved=float((diff < 0).mean()))


def diebold_mariano(e1, e2, h=6):
    """DM test on the absolute-error loss differential d = |e1| - |e2| (negative = model 1 better).

    Rectangular HAC variance with h-1 lags and the Harvey-Leybourne-Newbold small-sample correction.
    One-sided p-value for H1: model 1 has lower loss.
    """
    d = np.abs(np.asarray(e1)) - np.abs(np.asarray(e2))
    d = d[~np.isnan(d)]
    T = len(d)
    dc = d - d.mean()
    gam = [dc @ dc / T] + [dc[k:] @ dc[:-k] / T for k in range(1, h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0:
        return dict(T=T, DM=np.nan, p=np.nan)
    dm = d.mean() / np.sqrt(var) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dict(T=T, DM=float(dm), mean_loss_diff=float(d.mean()), p=float(stats.t.cdf(dm, df=T - 1)))


def holm(pvals):
    """Holm step-down adjusted p-values (NaN kept as NaN)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out