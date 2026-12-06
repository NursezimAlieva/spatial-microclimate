"""Step 3: download daily Sensor.Community files for the selected stations, average to hourly PM2.5.

File URL: https://archive.sensor.community/YYYY-MM-DD/YYYY-MM-DD_sds011_sensor_<id>.csv
Files are semicolon-separated; P1 = PM10, P2 = PM2.5. A day without a file is a 404 and is skipped.
Resumable: stations already saved in data/raw/sensorcommunity/ are skipped.
A station is saved only if EVERY day was either downloaded or confirmed missing (404).
"""
import io
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import ROOT, http_get, load_config

BASE = "https://archive.sensor.community"
FAILED = "failed"
WORKERS = 4


def parse_day(text, min_readings):
    """Raw CSV text of one sensor-day -> hourly PM2.5 means (UTC)."""
    df = pd.read_csv(io.StringIO(text), sep=";", usecols=["timestamp", "P2"])
    df["P2"] = pd.to_numeric(df["P2"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna()
    g = df.groupby(df["timestamp"].dt.floor("h"))["P2"].agg(pm25="mean", n="count")
    return g[g["n"] >= min_readings][["pm25"]]


def fetch_day(sid, day, stype, min_readings):
    d = day.strftime("%Y-%m-%d")
    try:
        r = http_get(f"{BASE}/{d}/{d}_{stype.lower()}_sensor_{sid}.csv", allow_404=True)
    except RuntimeError:
        return FAILED                       # server problem, not "no data"
    if r is None or not r.text.strip():
        return None                         # the day has no file
    try:
        return parse_day(r.text, min_readings)
    except (ValueError, KeyError):
        return None


def fetch_sensor(sid, days, cfg):
    results, todo = {}, list(days)
    for _ in range(3):                      # up to 3 passes over the days that failed
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            out = list(ex.map(
                lambda d: fetch_day(sid, d, cfg["sensor_type"], cfg["min_readings_per_hour"]), todo))
        failed = []
        for d, o in zip(todo, out):
            if isinstance(o, str):
                failed.append(d)
            else:
                results[d] = o
        todo = failed
        if not todo:
            break
        time.sleep(10)
    return results, todo


def main():
    cfg = load_config()
    city = cfg["city"]
    stations = pd.read_csv(ROOT / "data" / "interim" / f"stations_selected_{city}.csv")
    out_dir = ROOT / "data" / "raw" / "sensorcommunity"
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(cfg["start"], cfg["end"], freq="D")

    for i, sid in enumerate(stations["sensor_id"], 1):
        path = out_dir / f"{city}_{sid}.parquet"
        if path.exists():
            continue
        results, still_failed = fetch_sensor(sid, days, cfg)
        if still_failed:
            print(f"[{i}/{len(stations)}] sensor {sid}: {len(still_failed)} days kept failing -> "
                  f"NOT saved, run the script again later")
            continue
        parts = [p for p in results.values() if p is not None]
        if parts:
            df = pd.concat(parts).rename_axis("datetime_utc").reset_index()
            df["sensor_id"] = int(sid)
        else:
            df = pd.DataFrame(columns=["datetime_utc", "pm25", "sensor_id"])
        df.to_parquet(path, index=False)
        print(f"[{i}/{len(stations)}] sensor {sid}: {len(df)} hourly values from {len(parts)} days")


if __name__ == "__main__":
    main()