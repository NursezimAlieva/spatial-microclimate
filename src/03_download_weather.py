"""Step 4: hourly weather from Open-Meteo (no key, free for non-commercial use).

Two requests per 0.1 degree cell, because the models differ in which variables they have:
  ERA5-Land (0.1 deg):  temperature_2m, relative_humidity_2m
  ERA5      (0.25 deg): surface_pressure, precipitation, wind_speed_10m, wind_direction_10m
Stations are snapped to the 0.1 degree grid, so one pair of requests serves all stations in a cell.
Output: data/raw/weather/<city>_<lat>_<lon>.parquet. Resumable.
The script stops with a clear message if a variable comes back completely empty.
Open-Meteo asks for attribution (CC BY 4.0): cite it in the thesis.
"""
import time

import pandas as pd

from common import ROOT, http_get, load_config

URL = "https://archive-api.open-meteo.com/v1/archive"
LAND = ["temperature_2m", "relative_humidity_2m"]
ERA5 = ["surface_pressure", "precipitation", "wind_speed_10m", "wind_direction_10m"]


def cell(lat, lon):
    return round(lat, 1), round(lon, 1)


def fetch(lat, lon, cfg, variables, model):
    data = http_get(URL, {
        "latitude": lat, "longitude": lon,
        "start_date": cfg["start"], "end_date": cfg["end"],
        "hourly": ",".join(variables), "models": model,
        "timezone": "GMT", "wind_speed_unit": "ms",
    }).json()
    h = data["hourly"]
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(h[k]), errors="coerce") for k in variables})
    df.insert(0, "datetime_utc", pd.to_datetime(h["time"], utc=True))
    return df


def main():
    cfg = load_config()
    city = cfg["city"]
    st = pd.read_csv(ROOT / "data" / "interim" / f"stations_selected_{city}.csv")
    cells = sorted({cell(a, b) for a, b in zip(st["lat"], st["lon"])})
    out_dir = ROOT / "data" / "raw" / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (lat, lon) in enumerate(cells, 1):
        path = out_dir / f"{city}_{lat}_{lon}.parquet"
        if path.exists():
            continue
        df = fetch(lat, lon, cfg, LAND, "era5_land").merge(
            fetch(lat, lon, cfg, ERA5, "era5"), on="datetime_utc", how="outer")
        empty = [c for c in df.columns if df[c].isna().all()]
        if empty:
            raise SystemExit(f"Cell {lat},{lon}: these variables came back completely empty: {empty}")
        df.to_parquet(path, index=False)
        print(f"[{i}/{len(cells)}] cell {lat},{lon}: {len(df)} hours, missing share "
              f"{df.drop(columns='datetime_utc').isna().mean().max():.1%}")
        time.sleep(1)  # be polite to the free service


if __name__ == "__main__":
    main()