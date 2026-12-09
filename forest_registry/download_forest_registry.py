import argparse
import gzip
import json
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
PARCELS = BASE / "data" / "final_split_clean.gpkg"
S2_CSV = BASE / "output" / "sentinel2" / "all_all_sentinel2_10day_timeseries.csv"
OUT = BASE / "output" / "forest_registry"
CELL_DIR = OUT / "cells"

WFS = "https://gsavalik.envir.ee/geoserver/metsaregister/ows"
CELL = 5000      # m
MARGIN = 500     # m, so parcels near a cell edge still get their whole neighbourhood
PAGE = 5000
PAUSE = 0.5      # s between requests, be nice to the public server

parser = argparse.ArgumentParser()
parser.add_argument("--parcels", default="sentinel2",
                    help='"sentinel2" = parcels in the Sentinel-2 CSV (default), "all" = every parcel')
args = parser.parse_args()


def wfs_get(params, tries=6):
    base = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "outputFormat": "application/json"}
    for attempt in range(1, tries + 1):
        try:
            r = requests.post(WFS, data={**base, **params}, timeout=300)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            wait = min(10 * attempt, 60)
            print(f"  WFS error ({e.__class__.__name__}: {str(e)[:120]}), retry in {wait} s ({attempt}/{tries})", flush=True)
            time.sleep(wait)
    raise RuntimeError("WFS request failed repeatedly")


def wfs_all(params):
    """All features of a query, paged."""
    feats, start = [], 0
    while True:
        js = wfs_get({**params, "count": PAGE, "startIndex": start, "sortBy": "sys_id"})
        feats += js["features"]
        time.sleep(PAUSE)
        if len(js["features"]) < PAGE:
            return feats
        start += PAGE


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CELL_DIR.mkdir(exist_ok=True)

    # our parcels
    g = gpd.read_file(PARCELS).drop_duplicates("id_left")
    if args.parcels == "sentinel2":
        ids = set(pd.read_csv(S2_CSV, usecols=["id"])["id"].unique())
        g = g[g["id_left"].isin(ids)]
    g = g.to_crs(3301)[["id_left", "peapuuliik", "target", "geometry"]].rename(columns={"id_left": "id"})
    g["id"] = g["id"].astype("int64")
    print(f"Parcels: {len(g)}", flush=True)

    # 1. register stands per 5 km cell
    c = g.geometry.centroid
    cells = sorted(set(zip((c.x // CELL).astype(int), (c.y // CELL).astype(int))))
    print(f"Cells: {len(cells)}", flush=True)
    for i, (cx, cy) in enumerate(cells, 1):
        f = CELL_DIR / f"{cx}_{cy}.json.gz"
        if f.exists():
            continue
        bb = (cx * CELL - MARGIN, cy * CELL - MARGIN, (cx + 1) * CELL + MARGIN, (cy + 1) * CELL + MARGIN)
        feats = wfs_all({"typeNames": "metsaregister:eraldis", "srsName": "EPSG:3301",
                         "bbox": ",".join(map(str, bb)) + ",EPSG:3301"})
        tmp = f.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(feats, fh)
        tmp.replace(f)
        print(f"cell {i}/{len(cells)} ({cx},{cy}): {len(feats)} stands", flush=True)

    feats = []
    for cx, cy in cells:
        with gzip.open(CELL_DIR / f"{cx}_{cy}.json.gz", "rt", encoding="utf-8") as fh:
            feats += json.load(fh)
    reg = gpd.GeoDataFrame.from_features(feats, crs=3301).drop_duplicates("sys_id")
    reg = reg[reg.geometry.notna() & ~reg.geometry.is_empty].copy()
    reg["geometry"] = reg.geometry.make_valid()
    reg.to_file(OUT / "registry_stands.gpkg", driver="GPKG")
    print(f"Register stands downloaded: {len(reg)}", flush=True)

    # 2. spatial match: register stand with the largest overlap
    g["parcel_area"] = g.area
    reg["reg_area"] = reg.area
    reg_cols = [col for col in reg.columns if col != "geometry"]
    ov = gpd.overlay(g[["id", "parcel_area", "geometry"]],
                     reg[["sys_id", "id", "reg_area", "geometry"]].rename(columns={"id": "reg_id"}),
                     how="intersection", keep_geom_type=True)
    ov["ov_area"] = ov.area
    best = ov.sort_values("ov_area").groupby("id").tail(1)
    best = best.assign(
        overlap_share_parcel=(best.ov_area / best.parcel_area).round(4),
        overlap_share_reg=(best.ov_area / best.reg_area).round(4),
    )
    n_stands = ov.groupby("id").size().rename("n_reg_stands_overlapping")
    m = (g.drop(columns="geometry")
          .merge(best[["id", "sys_id", "overlap_share_parcel", "overlap_share_reg"]], on="id", how="left")
          .merge(n_stands, on="id", how="left")
          .merge(reg[reg_cols].rename(columns={"id": "reg_id"}).add_prefix("reg_")
                 .rename(columns={"reg_sys_id": "sys_id", "reg_reg_id": "reg_id"}), on="sys_id", how="left"))
    m["same_id"] = m["id"] == m["reg_id"]
    print(f"Matched: {m['sys_id'].notna().sum()} of {len(m)}", flush=True)

    # 3. composition of the matched stands
    comp_file = OUT / "composition_raw.csv"
    want = sorted(set(m["reg_id"].dropna().astype("int64")))
    have = set(pd.read_csv(comp_file, usecols=["eraldis_id"])["eraldis_id"]) if comp_file.exists() else set()
    todo = [x for x in want if x not in have]
    print(f"Composition: {len(want)} stands, {len(todo)} to download", flush=True)
    for k in range(0, len(todo), 300):
        chunk = todo[k:k + 300]
        js = wfs_all({"typeNames": "metsaregister:eraldis_element",
                      "cql_filter": f"eraldis_id IN ({','.join(map(str, chunk))})"})
        rows = pd.DataFrame([ft["properties"] for ft in js])
        if rows.empty:  # stands without composition: mark as done
            rows = pd.DataFrame({"eraldis_id": chunk})
        rows.to_csv(comp_file, mode="a", index=False, header=not comp_file.exists())
        print(f"composition {min(k + 300, len(todo))}/{len(todo)}", flush=True)

    comp = pd.read_csv(comp_file).dropna(subset=["puuliik_kood"])
    comp = comp.sort_values("versioon").drop_duplicates(["eraldis_id", "rinne_kood", "puuliik_kood"], keep="last")
    # Main layer = canopy layer "1"; young stands (development class S) have no layer 1
    # and record their trees under layer "-", so use that when layer 1 is missing.
    comp["rinne_kood"] = comp["rinne_kood"].astype(str)
    has_1 = set(comp.loc[comp["rinne_kood"] == "1", "eraldis_id"])
    is_main = (comp["rinne_kood"] == "1") | ((comp["rinne_kood"] == "-") & ~comp["eraldis_id"].isin(has_1))
    main = comp[is_main].sort_values(["eraldis_id", "osakaal"], ascending=[True, False])
    m = m.merge(main.groupby("eraldis_id")["rinne_kood"].first().rename("composition_layer"),
                left_on="reg_id", right_index=True, how="left")
    main["rank"] = main.groupby("eraldis_id").cumcount() + 1
    main = main[main["rank"] <= 5]
    wide = main.pivot(index="eraldis_id", columns="rank", values=["puuliik_kood", "osakaal"])
    wide.columns = [f"{'liik' if a == 'puuliik_kood' else 'osakaal'}_{b}" for a, b in wide.columns]
    wide = wide[[f"{p}_{n}" for n in range(1, 6) for p in ("liik", "osakaal") if f"{p}_{n}" in wide.columns]]
    m = m.merge(wide, left_on="reg_id", right_index=True, how="left")

    m.to_csv(OUT / "parcel_registry.csv", index=False)
    good = m["overlap_share_parcel"] >= 0.5
    print("\nDONE")
    print(f"Parcels: {len(m)} | matched: {m['sys_id'].notna().sum()} | overlap >= 50%: {good.sum()} | same id: {m['same_id'].sum()}")
    print(f"Main species agrees (overlap >= 50%): {(m.loc[good, 'peapuuliik'] == m.loc[good, 'reg_peapuuliik_kood']).mean():.1%}")
    print(f"Saved: {OUT / 'parcel_registry.csv'}")


if __name__ == "__main__":
    main()
