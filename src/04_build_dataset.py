"""Week 2: clean PM2.5, drop faulty stations, attach weather.

Output: data/processed/<city>_hourly.parquet  (long format, one row per station and hour, UTC)
        reports/data_quality.csv               (per-station quality numbers, kept flag, reason for dropping)
"""
import glob

import numpy as np
import pandas as pd

from common import ROOT, load_config

PM_MIN, PM_MAX = 0.0, 250.0   # hourly PM2.5 above 250 ug/m3 is a sensor fault in this region
SPIKE_FACTOR, SPIKE_ADD = 4.0, 60.0   # value is a spike if > 4 x city median of that hour + 60


def load_pm25(city, start, end):
    files = sorted(glob.glob(str(ROOT / "data" / "raw" / "sensorcommunity" / f"{city}_*.parquet")))
    if not files:
        raise SystemExit("No PM2.5 files found. Run 02_download_pm25.py first.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df = df.drop_duplicates(["sensor_id", "datetime_utc"])
    df.loc[(df["pm25"] < PM_MIN) | (df["pm25"] > PM_MAX), "pm25"] = np.nan
    wide = df.pivot(index="datetime_utc", columns="sensor_id", values="pm25")
    full = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", tz="UTC")
    return wide.reindex(full)


def clean(wide, cfg):
    """Quality control. Returns (cleaned wide table of kept stations, per-station report).

    1. Spike removal: a value far above the city median of the same hour becomes missing.
    2. Station rules (any failure drops the station):
       - completeness below min_completeness
       - median outside [min_median, max_median]       (stuck-low or stuck-high sensor)
       - more than max_pct_below_1 % of values below 1  (reads about zero)
       - more than max_spike_share of values were spikes
       - correlation with the city median below min_corr (gross failure only; kept loose on purpose,
         because filtering hard on similarity to the network would inflate spatial autocorrelation)
    3. Gaps of at most max_gap_hours are interpolated; longer gaps stay missing.
    """
    city_med = wide.median(axis=1)
    spike = wide.gt(SPIKE_FACTOR * city_med + SPIKE_ADD, axis=0)
    n_valid = wide.notna().sum()
    wide = wide.mask(spike)
    r = pd.DataFrame({
        "completeness": wide.notna().mean(),
        "median": wide.median(),
        "pct_below_1": (wide < 1).sum() / wide.notna().sum() * 100,
        "spike_share": spike.sum() / n_valid,
        "corr_with_median": wide.apply(lambda c: c.corr(city_med)),
    })
    reasons = pd.DataFrame({
        "incomplete": r["completeness"] < cfg.get("min_completeness", 0.80),
        "median_out_of_range": ~r["median"].between(cfg.get("min_median", 1.5), cfg.get("max_median", 15.0)),
        "reads_near_zero": r["pct_below_1"] > cfg.get("max_pct_below_1", 30.0),
        "spiky": r["spike_share"] > cfg.get("max_spike_share", 0.02),
        "uncorrelated": r["corr_with_median"] < cfg.get("min_corr_median", 0.5),
    })
    r["kept"] = ~reasons.any(axis=1)
    r["dropped_because"] = reasons.apply(lambda row: ",".join(row.index[row]), axis=1)
    wide = wide.loc[:, r["kept"]].interpolate(limit=cfg["max_gap_hours"], limit_area="inside")
    return wide, r.round(3)


def load_weather(city, stations):
    """Attach the weather of each station's 0.1-degree cell."""
    frames = []
    for _, s in stations.iterrows():
        lat, lon = round(s["lat"], 1), round(s["lon"], 1)
        path = ROOT / "data" / "raw" / "weather" / f"{city}_{lat}_{lon}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing weather file {path.name}. Run 03_download_weather.py first.")
        w = pd.read_parquet(path)
        w["datetime_utc"] = pd.to_datetime(w["datetime_utc"], utc=True)
        w["sensor_id"] = int(s["sensor_id"])
        frames.append(w)
    met = pd.concat(frames, ignore_index=True)
    return met.rename(columns={
        "temperature_2m": "t2m_c", "relative_humidity_2m": "rh", "surface_pressure": "sp_hpa",
        "precipitation": "precip_mm", "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_dir"})


def main():
    cfg = load_config()
    city = cfg["city"]
    stations = pd.read_csv(ROOT / "data" / "interim" / f"stations_selected_{city}.csv").drop_duplicates("sensor_id")

    wide = load_pm25(city, cfg["start"], cfg["end"])
    wide, report = clean(wide, cfg)
    (ROOT / "reports").mkdir(exist_ok=True)
    report.rename_axis("sensor_id").to_csv(ROOT / "reports" / "data_quality.csv")
    print(f"Stations kept: {wide.shape[1]} of {report.shape[0]} "
          f"(proposal requires at least {cfg['min_stations']})")
    print(report[~report["kept"]][["median", "pct_below_1", "corr_with_median", "dropped_because"]].to_string())

    long = (wide.rename_axis("datetime_utc").reset_index()
            .melt(id_vars="datetime_utc", var_name="sensor_id", value_name="pm25"))
    long["sensor_id"] = long["sensor_id"].astype(int)
    st = stations[stations["sensor_id"].isin(wide.columns)]
    long = long.merge(st[["sensor_id", "lat", "lon"]], on="sensor_id", how="left")

    out = long.merge(load_weather(city, st), on=["datetime_utc", "sensor_id"], how="left")
    out = out.sort_values(["sensor_id", "datetime_utc"]).reset_index(drop=True)
    path = ROOT / "data" / "processed" / f"{city}_hourly.parquet"
    out.to_parquet(path, index=False)
    print(f"Saved {len(out):,} rows to {path}")


if __name__ == "__main__":
    main()