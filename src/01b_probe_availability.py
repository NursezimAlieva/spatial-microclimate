"""Step 2: find sensors with data all year (12 sample days each), then pick a spatially spread subset."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import ROOT, http_get, load_config

BASE = "https://archive.sensor.community"


def has_day(sid, day, stype):
    d = day.strftime("%Y-%m-%d")
    try:
        r = http_get(f"{BASE}/{d}/{d}_{stype.lower()}_sensor_{sid}.csv", allow_404=True)
    except RuntimeError:
        return False          # server problem: count as missing (the threshold allows a few misses)
    return r is not None and len(r.text) > 500


def farthest_point(xy, k):
    """Greedy pick of k points that are as spread out as possible."""
    chosen = [0]
    d = np.linalg.norm(xy - xy[0], axis=1)
    while len(chosen) < min(k, len(xy)):
        i = int(d.argmax())
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(xy - xy[i], axis=1))
    return chosen


def main():
    cfg = load_config()
    city = cfg["city"]
    st = pd.read_csv(ROOT / "data" / "interim" / f"stations_{city}.csv").drop_duplicates("sensor_id")
    probe_days = [d + pd.Timedelta(days=14) for d in pd.date_range(cfg["start"], cfg["end"], freq="MS")]
    jobs = [(sid, d) for sid in st["sensor_id"] for d in probe_days]
    print(f"{city}: probing {len(st)} sensors x {len(probe_days)} days = {len(jobs)} requests ...")

    with ThreadPoolExecutor(max_workers=8) as ex:
        found = list(ex.map(lambda j: has_day(j[0], j[1], cfg["sensor_type"]), jobs))
    st["probe_days"] = pd.Series(found).groupby([j[0] for j in jobs]).sum().reindex(st["sensor_id"]).to_numpy()
    st.to_csv(ROOT / "reports" / f"probe_{city}.csv", index=False)

    good = st[st["probe_days"] >= cfg["probe_min_days"]].reset_index(drop=True)
    print(f"{len(good)} sensors have data on at least {cfg['probe_min_days']} of {len(probe_days)} probe days")
    if len(good) < cfg["min_stations"]:
        print("WARNING: fewer than the 20 stations the proposal needs. Try another city or lower probe_min_days.")
    if len(good) > cfg["max_stations"]:
        xy = np.column_stack([good["lon"] * np.cos(np.radians(good["lat"].mean())), good["lat"]])
        good = good.iloc[farthest_point(xy, cfg["max_stations"])]
    good.to_csv(ROOT / "data" / "interim" / f"stations_selected_{city}.csv", index=False)
    print(f"Saved {len(good)} selected stations -> data/interim/stations_selected_{city}.csv")


if __name__ == "__main__":
    main()