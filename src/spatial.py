"""Spatial helpers: projection, k-NN / distance-band / inverse-distance weights, spatial lag.

All weights are dense and row-standardised. A weights matrix has one row per QUERY station and one
column per SOURCE station, so the same code serves the normal case (query = source) and the
spatial block cross-validation (query = held-out stations, source = training stations only).
"""
import numpy as np
from scipy.spatial.distance import cdist


def project(lat, lon):
    """Local equirectangular projection to metres (accurate enough for one city)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0, lon0 = lat.mean(), lon.mean()
    x = (lon - lon0) * 111_320.0 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110_540.0
    return np.column_stack([x, y])


def distances(xy_query, xy_source, query_ids=None, source_ids=None):
    """Pairwise distances in metres; a station is never its own neighbour (distance set to inf)."""
    d = cdist(xy_query, xy_source)
    if query_ids is not None and source_ids is not None:
        d[np.asarray(query_ids)[:, None] == np.asarray(source_ids)[None, :]] = np.inf
    return d


def weights(d, kind="knn", k=6, band=None):
    """Row-standardised weights from a distance matrix.

    kind: 'knn' (k nearest), 'band' (all within `band` metres), 'inverse' (1/d, all sources).
    """
    w = np.zeros_like(d, dtype=float)
    if kind == "knn":
        idx = np.argsort(d, axis=1)[:, :k]
        rows = np.arange(d.shape[0])[:, None]
        w[rows, idx] = 1.0
    elif kind == "band":
        if band is None:
            raise ValueError("band distance (metres) required")
        w[d <= band] = 1.0
    elif kind == "inverse":
        finite = np.isfinite(d) & (d > 0)
        w[finite] = 1.0 / d[finite]
    else:
        raise ValueError(kind)
    w[~np.isfinite(d)] = 0.0
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)


def spatial_lag(values, w):
    """(W y)_i for every time step. values: T x n_source (NaN allowed), w: n_query x n_source.

    Missing neighbours are skipped and the remaining weights renormalised, so a few offline
    sensors do not wipe out the feature. Returns T x n_query (NaN if no neighbour has data).
    """
    ok = ~np.isnan(values)
    num = np.nan_to_num(values) @ w.T
    den = ok.astype(float) @ w.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def local_moran(values_query, values_source, w):
    """Local Moran's I_i at every time step (z-scored with the network mean/std of the sources).

    I_i = z_i * sum_j w_ij z_j. Returns T x n_query.
    """
    mu = np.nanmean(values_source, axis=1, keepdims=True)
    sd = np.nanstd(values_source, axis=1, keepdims=True)
    sd = np.where(sd > 0, sd, np.nan)
    zq = (values_query - mu) / sd
    zs = (values_source - mu) / sd
    return zq * spatial_lag(zs, w)