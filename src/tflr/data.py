import io
import json
import urllib.request
from pathlib import Path

import numpy as np

OPENML = {
    "authorship": 42834, "bodyfat": 42837, "calhousing": 42839, "cold": 47586, "cpu": 42841, "diau": 47587,
    "dtt": 47585, "elevators": 42845, "fried": 42846, "glass": 42847, "heat": 47584, "housing": 42850, "iris": 42851,
    "pendigits": 42856, "segment": 42859, "spo": 47583, "stock": 42862, "vehicle": 42863, "vowel": 42865,
    "wine": 42867, "wisconsin": 42869,
}
DATASETS = ["iris", "wine", "glass", "vehicle", "authorship", "housing", "stock", "vowel", "cold", "diau", "bodyfat",
            "segment", "wisconsin", "cpu", "spo", "heat", "dtt", "calhousing", "elevators", "fried", "pendigits"]
LARGE = ["calhousing", "elevators", "fried", "pendigits"]
SEMI_SYNTHETIC = ["authorship", "bodyfat", "calhousing", "cpu", "elevators", "fried", "glass", "housing", "iris",
                  "pendigits", "segment", "stock", "vehicle", "vowel", "wine", "wisconsin"]
INCOMPLETE = ["iris", "wine", "glass", "vehicle", "authorship", "housing", "stock", "vowel", "bodyfat", "segment",
              "wisconsin", "cpu"]
GROUPS = {"all": DATASETS, "large": LARGE, "semi-synthetic": SEMI_SYNTHETIC, "incomplete": INCOMPLETE,
          "not-large": [d for d in DATASETS if d not in LARGE]}


def names(spec: str) -> list[str]:
    out = []
    for part in spec.split(","):
        out += GROUPS.get(part, [part])
    return out


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "tflr-data"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def download(root: Path, datasets: list[str]) -> None:
    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        meta = json.loads(_get(f"https://www.openml.org/api/v1/json/data/{OPENML[name]}"))["data_set_description"]
        targets = meta["default_target_attribute"].split(",")
        ignored = meta.get("ignore_attribute") or []
        ignored = ignored if isinstance(ignored, list) else [ignored]
        frame = pd.read_parquet(io.BytesIO(_get(meta["parquet_url"])))
        features = [c for c in frame.columns
                    if c not in targets and c not in ignored and c != meta.get("row_id_attribute")]
        np.savez_compressed(root / f"{name}.npz", X=frame[features].to_numpy(dtype=np.float64),
                            Y=frame[targets].to_numpy(dtype=np.float64))
        print(f"{name}: {len(frame)} rows, {len(features)} features, {len(targets)} labels", flush=True)


def load(root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(root / f"{name}.npz")
    return z["X"], z["Y"].astype(int)
