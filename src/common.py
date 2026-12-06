"""Shared helpers: config loading and a polite HTTP getter with retries."""
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
_session = requests.Session()
_session.headers["User-Agent"] = "spatial-microclimate-thesis/0.1 (student research project)"


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def http_get(url, params=None, max_retries=5, allow_404=False):
    for attempt in range(max_retries):
        try:
            r = _session.get(url, params=params, timeout=60)
        except requests.RequestException as e:
            print(f"  attempt {attempt + 1}: {type(e).__name__}: {e}")
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404 and allow_404:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            print(f"  attempt {attempt + 1}: HTTP {r.status_code}")
            time.sleep(2 ** attempt * 2)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"Request kept failing: {url}")
