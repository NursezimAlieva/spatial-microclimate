"""Week 1, step 1: find outdoor PM sensors around each candidate city (Sensor.Community, no key).

The area filter returns sensors that reported in the last minutes, so sensors that are
currently offline are not listed. That is fine for ranking cities; the cleaning step later
drops stations with too little data anyway.

Output: reports/city_ranking.csv and data/interim/stations_<city>.csv
"""
import pandas as pd

from common import ROOT, http_get, load_config

AREA_URL = "https://data.sensor.community/airrohr/v1/filter/area={lat},{lon},{km}&type={stype}"


def stations_for_city(name, lat, lon, cfg):
    url = AREA_URL.format(lat=lat, lon=lon, km=cfg["radius_km"], stype=cfg["sensor_type"])
    records = http_get(url).json()
    rows = {}
    for rec in records:
        sensor = rec.get("sensor", {})
        loc = rec.get("location", {})
        if (sensor.get("sensor_type") or {}).get("name", "").upper() != cfg["sensor_type"].upper():
            continue
        if str(loc.get("indoor")) in ("1", "True", "true"):
            continue  # indoor sensors do not measure ambient air
        try:
            rows[sensor["id"]] = {
                "city": name,
                "sensor_id": int(sensor["id"]),
                "lat": float(loc["latitude"]),
                "lon": float(loc["longitude"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(rows.values())


def main():
    cfg = load_config()
    (ROOT / "data" / "interim").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    summary = []
    for name, c in cfg["candidate_cities"].items():
        df = stations_for_city(name, c["lat"], c["lon"], cfg)
        df.to_csv(ROOT / "data" / "interim" / f"stations_{name}.csv", index=False)
        summary.append({"city": name, "active_outdoor_sensors": len(df),
                        "meets_min_stations": len(df) >= cfg["min_stations"]})
        print(f"{name}: {len(df)} active outdoor {cfg['sensor_type']} sensors")
    out = pd.DataFrame(summary).sort_values("active_outdoor_sensors", ascending=False)
    out.to_csv(ROOT / "reports" / "city_ranking.csv", index=False)
    print("\n", out.to_string(index=False))
    print("\nNext: set `city:` in config.yaml, then run 02_download_pm25.py and 03_download_weather.py")


if __name__ == "__main__":
    main()
