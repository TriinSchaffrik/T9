import os
import argparse
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import geopandas as gpd
import pandas as pd

from sentinelhub.exceptions import SHRateLimitWarning
from sentinelhub import (
    DataCollection,
    Geometry,
    CRS
)

from sentinel_api import (
    get_config,
    check_token,
    load_env_file,
    apply_filters,
    request_with_retry,
    parse_stats,
)

# sentinelhub retries rate-limit hits itself
warnings.filterwarnings("ignore", category=SHRateLimitWarning)

# T9 folder (one level up from this script)
BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
OUT_DIR = BASE / "output" / "sentinel2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Input / output

INPUT = str(DATA / "final_split_clean.gpkg")

ID_COL = "id_left"

# Filter if desired. Default: everything (all subregions, all splits).
# Subregions overlap, so the same parcel (same id_left + geometry) can appear
# several times in the input - each parcel is downloaded only once.
_parser = argparse.ArgumentParser()
_parser.add_argument("--subregion", default="all", help='e.g. "Subregion2" or "all"')
_parser.add_argument("--split", default="all", help='"train", "val", "test" or "all"')
_parser.add_argument("--workers", type=int, default=2, help="parallel requests")
_args = _parser.parse_args()
SELECT_SUBREGION = None if _args.subregion == "all" else _args.subregion
SELECT_SPLIT = None if _args.split == "all" else _args.split
WORKERS = _args.workers

OUTPUT = str(OUT_DIR / f"{SELECT_SUBREGION or 'all'}_{SELECT_SPLIT or 'all'}_sentinel2_10day_timeseries.csv")
FAILED_LOG = OUTPUT.replace(".csv", "_failed.txt")

# Time range

START = "2025-01-01"
END   = "2025-12-31"

# API / download config

MAX_RETRIES = 10
SLEEP_BETWEEN_REQUESTS = 0.15
MAX_CONSECUTIVE_FAILURES = 50   # stop (e.g. quota exhausted) instead of failing every parcel

DEBUG = False
DEBUG_N_PER_SPLIT = 5

# Authentication - from .env file (see .env.example)

load_env_file()

DIRECT_CLIENT_ID = os.environ.get("CDSE_CLIENT_ID")
DIRECT_CLIENT_SECRET = os.environ.get("CDSE_CLIENT_SECRET")

if not DIRECT_CLIENT_ID or not DIRECT_CLIENT_SECRET:
    raise RuntimeError(
        "CDSE_CLIENT_ID / CDSE_CLIENT_SECRET are missing. Create a .env file "
        "in the T9 folder (see .env.example) or set them as environment variables."
    )

SH_BASE_URL = "https://sh.dataspace.copernicus.eu"
SH_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_S2L2A = DataCollection.SENTINEL2_L2A.define_from(
    name="s2l2a_cdse",
    service_url=SH_BASE_URL
)

# Evalscript

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL", "dataMask"],
      units: ["REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE",
              "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE",
              "DN", "DN"]
    }],
    output: [
      { id: "bands", bands: 10, sampleType: "FLOAT32" },
      { id: "indices", bands: 6, sampleType: "FLOAT32" },
      { id: "dataMask", bands: 1, sampleType: "UINT8" }
    ]
  };
}

function evaluatePixel(sample) {
  let good = sample.dataMask == 1 && (sample.SCL == 4 || sample.SCL == 5 || sample.SCL == 6);

  let ndvi = (sample.B08 - sample.B04) / (sample.B08 + sample.B04 + 1e-6);
  let ndre = (sample.B08 - sample.B05) / (sample.B08 + sample.B05 + 1e-6);
  let ndmi = (sample.B08 - sample.B11) / (sample.B08 + sample.B11 + 1e-6);
  let nbr  = (sample.B08 - sample.B12) / (sample.B08 + sample.B12 + 1e-6);

  let evi = 2.5 * ((sample.B08 - sample.B04) / (sample.B08 + 6.0 * sample.B04 - 7.5 * sample.B02 + 1.0 + 1e-6));
  let cire = (sample.B08 / (sample.B05 + 1e-6)) - 1.0;

  if (good) {
    return {
      bands: [
        sample.B02, sample.B03, sample.B04, sample.B05, sample.B06,
        sample.B07, sample.B08, sample.B8A, sample.B11, sample.B12
      ],
      indices: [ndvi, ndre, ndmi, nbr, evi, cire],
      dataMask: [1]
    };
  } else {
    return {
      bands: [NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
      indices: [NaN, NaN, NaN, NaN, NaN, NaN],
      dataMask: [0]
    };
  }
}
"""

def main():
    gdf = gpd.read_file(INPUT)

    print("Columns:")
    print(gdf.columns.tolist())
    print("Input CRS:", gdf.crs)
    print("Bounds before reprojection:", gdf.total_bounds)

    if ID_COL not in gdf.columns:
        raise ValueError(f"Missing ID column: {ID_COL}")

    gdf = gdf.rename(columns={ID_COL: "id"})
    gdf = apply_filters(gdf, SELECT_SUBREGION, SELECT_SPLIT)

    if gdf.empty:
        raise ValueError("No objects left after filtering.")

    # Same parcel listed under several (overlapping) subregions -> keep one
    n_before = len(gdf)
    gdf = gdf.drop_duplicates(subset="id").copy()
    print(f"Unique parcels: {len(gdf)} (dropped {n_before - len(gdf)} duplicate rows)")

    if DEBUG:
        gdf = gdf.sample(n=min(20, len(gdf)), random_state=42)

    # resolution=(10, 10) is in CRS units, so reproject to metres (EPSG:3301)
    if gdf.crs != "EPSG:3301":
        gdf = gdf.to_crs(3301)

    # Resume: skip parcels already in the output file
    done = set()
    if os.path.exists(OUTPUT):
        done = set(pd.read_csv(OUTPUT, usecols=["id"])["id"].unique())
    todo = gdf[~gdf["id"].isin(done)]
    print(f"Already downloaded: {len(done)} | to do: {len(todo)} | workers: {WORKERS}")

    new_config = lambda: get_config(DIRECT_CLIENT_ID, DIRECT_CLIENT_SECRET, SH_BASE_URL, SH_TOKEN_URL)
    check_token(new_config())

    local = threading.local()
    write_lock = threading.Lock()
    state = {"ok": 0, "failed": 0, "consecutive_failed": 0, "stop": False}
    header_needed = not os.path.exists(OUTPUT)
    t0 = time.time()

    def work(row):
        if state["stop"]:
            return row, None
        if not hasattr(local, "config"):
            local.config = new_config()
        geom = Geometry(row["geometry"], CRS(3301))
        data, local.config = request_with_retry(
            row["id"], geom, local.config,
            EVALSCRIPT, (START, END), "P10D", CDSE_S2L2A,
            refresh_config_fn=new_config,
            max_retries=MAX_RETRIES
        )
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        return row, data

    rows = [r._asdict() for r in todo.itertuples(index=False)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(work, r) for r in rows]
        for fut in as_completed(futures):
            row, data = fut.result()
            if state["stop"] and data is None:
                continue
            with write_lock:
                if data is not None:
                    parsed = parse_stats(data, row)
                    if parsed:
                        df_row = pd.DataFrame(parsed).drop(columns=["split", "subregion"], errors="ignore")
                        df_row.to_csv(OUTPUT, mode="a", index=False, header=header_needed, encoding="utf-8")
                        header_needed = False
                    state["ok"] += 1
                    state["consecutive_failed"] = 0
                else:
                    state["failed"] += 1
                    state["consecutive_failed"] += 1
                    with open(FAILED_LOG, "a", encoding="utf-8") as f:
                        f.write(f"{row['id']}\n")
                    if state["consecutive_failed"] >= MAX_CONSECUTIVE_FAILURES:
                        print(f"STOPPING: {MAX_CONSECUTIVE_FAILURES} consecutive failures (quota / credentials?)")
                        state["stop"] = True
                n = state["ok"] + state["failed"]
                if n % 100 == 0 or n == len(rows):
                    rate = n / (time.time() - t0)
                    eta_h = (len(rows) - n) / rate / 3600 if rate else float("nan")
                    print(f"{n}/{len(rows)} | ok {state['ok']} | failed {state['failed']} | {rate*60:.0f}/min | ETA {eta_h:.1f} h", flush=True)

    print("\nDONE" if not state["stop"] else "\nSTOPPED EARLY - rerun to resume")
    print(f"OK: {state['ok']} | failed: {state['failed']} (ids in {FAILED_LOG})")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
