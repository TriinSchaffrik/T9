import argparse
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize
from rasterstats import zonal_stats
from shapely.geometry import box

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "combine"))
from soil_codes import match_code  # noqa: E402

DATA = BASE / "data"
OUT = BASE / "output"

SOIL_URL = "https://geoportaal.maaruum.ee/docs/muld/Mullakaart_GDB.zip"
SOIL_DIR = DATA / "maaruum_soilmap_download"
SOIL_MAP = SOIL_DIR / "extracted" / "Mullakaart.gdb"
LOOKUP = DATA / "soil_siffer_groups.csv"

HEIGHT = DATA / "H_20_21_22_23.tif"          # Subregion 2 + 1 km, 10 m, EPSG:3301
SUBREGION = DATA / "Subregions" / "Subregion2.shp"
STANDS = DATA / "final_split_clean.gpkg"

OUT_TIF = OUT / "soil_groups_10m.tif"
OUT_STANDS = OUT / "subregion2_stand_height_soil.csv"
OUT_PIXELS = OUT / "subregion2_pixels_height_soil.csv"

# Sentinel-2 pixel grid used for the pixel downloads in the TreeSpecies project:
# EPSG:3301, 10 m, pixel edges at x = S2_X0 + n*10, y = S2_Y0 + n*10
S2_X0, S2_Y0 = 461678.49, 6456097.71
NODATA = 255


def download_soil_map():
    """Download and unzip the soil map (whole Estonia, ~560 MB) unless it is already there."""
    zip_path = SOIL_DIR / "Mullakaart_GDB.zip"
    if not SOIL_MAP.exists():
        SOIL_DIR.mkdir(parents=True, exist_ok=True)
        if not zip_path.exists():
            with requests.get(SOIL_URL, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(SOIL_DIR / "extracted")
    print("Soil map:", SOIL_MAP, SOIL_MAP.exists(), flush=True)


def soil_groups(lut, bounds):
    """Soil polygons in the height-raster area with group, moisture, base status.

    The map's Siffer/Sif1 field has ~1,000 spellings in this area for ~100 real soil codes;
    match_code reduces a raw code to a code in the lookup table.
    """
    codes = set(lut["siffer"])
    soil = gpd.read_file(SOIL_MAP, bbox=tuple(bounds)).clip(box(*bounds))
    raw = soil["Sif1"].where(soil["Sif1"].fillna("").str.strip() != "", soil["Siffer"])
    soil["siffer"] = raw.map(lambda r: match_code(r, codes))
    soil = soil.merge(lut, on="siffer", how="left")

    area_ha = soil.area / 1e4
    print(f"{len(soil):,} soil polygons, unmatched area "
          f"{area_ha[soil['group'].isna()].sum() / area_ha.sum():.2%}")
    print(area_ha.groupby(soil["group"]).sum().sort_values(ascending=False).round(0).to_string())
    return soil


def soil_raster(soil, grid):
    """Soil raster on the height-raster grid. Band 1 = soil group id, band 2 = moisture,
    band 3 = base status, 255 = no data. A pixel gets the polygon under its centre."""
    bands = []
    for col in ["group_id", "moisture", "base_status"]:
        ok = soil[col].fillna("") != ""
        bands.append(rasterize(zip(soil.geometry[ok], soil[col][ok].astype(int)),
                               out_shape=(grid["height"], grid["width"]), transform=grid["transform"],
                               fill=NODATA, dtype="uint8"))

    profile = grid.copy()
    profile.update(count=3, dtype="uint8", nodata=NODATA, compress="deflate", tiled=True)
    with rasterio.open(OUT_TIF, "w", **profile) as dst:
        dst.write(np.stack(bands))
        dst.descriptions = ("soil_group_id", "soil_moisture", "soil_base")
    print("Saved", OUT_TIF, flush=True)


def stand_table(grid, group_names):
    """One row per Subregion 2 stand: height statistics, majority soil group,
    mean moisture and base status (pixels with centre in the stand)."""
    stands = gpd.read_file(STANDS)
    stands = stands[stands["subregion"] == "Subregion2"].drop_duplicates("id_left").reset_index(drop=True)

    h = pd.DataFrame(zonal_stats(stands, HEIGHT, stats="mean median std min max count", nodata=grid["nodata"]))
    g = zonal_stats(stands, OUT_TIF, band=1, stats="majority count", nodata=NODATA)
    m = zonal_stats(stands, OUT_TIF, band=2, stats="mean", nodata=NODATA)
    b = zonal_stats(stands, OUT_TIF, band=3, stats="mean", nodata=NODATA)

    st = pd.DataFrame({"id": stands["id_left"].astype("int64")})
    for k in ["mean", "median", "std", "min", "max"]:
        st[f"height_{k}"] = h[k]
    st["height_pixel_count"] = h["count"]
    st["soil_group_id"] = pd.array([x["majority"] for x in g], dtype="Int64")
    st["soil_group"] = st["soil_group_id"].map(group_names)
    st["soil_moisture"] = pd.Series([x["mean"] for x in m], dtype=float).round(3)
    st["soil_base"] = pd.Series([x["mean"] for x in b], dtype=float).round(3)
    st["soil_pixel_count"] = [x["count"] for x in g]
    st.to_csv(OUT_STANDS, index=False)
    print(f"Saved {OUT_STANDS}: {len(st):,} stands", flush=True)
    return stands


def pixel_table(stands, group_names):
    """One row per 10 m pixel on the Sentinel-2 grid whose centre is inside
    Subregion 2 and that has height or land-soil data (open sea is left out).

    The height/soil grid is ~3 m offset from the Sentinel-2 grid, so each pixel takes the
    height and soil value under its centre. `id` is the stand the pixel belongs to (empty
    outside stands). Written in blocks of 500 rows.
    """
    sub = gpd.read_file(SUBREGION).to_crs(3301)
    minx, miny, maxx, maxy = sub.total_bounds
    gx0 = S2_X0 + 10 * np.floor((minx - S2_X0) / 10)
    gx1 = S2_X0 + 10 * np.ceil((maxx - S2_X0) / 10)
    gy0 = S2_Y0 + 10 * np.floor((miny - S2_Y0) / 10)
    gy1 = S2_Y0 + 10 * np.ceil((maxy - S2_Y0) / 10)
    W, H = int(round((gx1 - gx0) / 10)), int(round((gy1 - gy0) / 10))
    s2_transform = rasterio.transform.from_origin(gx0, gy1, 10, 10)
    print(f"Sentinel-2 grid: {W} x {H} pixels, top-left corner ({gx0:.2f}, {gy1:.2f})", flush=True)

    inside = rasterize(sub.geometry, out_shape=(H, W), transform=s2_transform, fill=0, dtype="uint8")
    stand_idx = rasterize(zip(stands.geometry, range(1, len(stands) + 1)), out_shape=(H, W),
                          transform=s2_transform, fill=0, dtype="int32")
    stand_ids = np.concatenate([[0], stands["id_left"].astype("int64").values])

    with rasterio.open(HEIGHT) as src:
        height_arr = src.read(1)
        h_left, h_top, h_nodata = src.transform.c, src.transform.f, src.nodata
    with rasterio.open(OUT_TIF) as src:
        soil_arr = src.read()

    OUT_PIXELS.unlink(missing_ok=True)
    n_rows = 0
    for r0 in range(0, H, 500):
        rows, cols = np.nonzero(inside[r0:r0 + 500])
        rows += r0
        x = gx0 + (cols + 0.5) * 10
        y = gy1 - (rows + 0.5) * 10
        hr = np.floor((h_top - y) / 10).astype(int)       # height/soil pixel under the centre
        hc = np.floor((x - h_left) / 10).astype(int)
        hv = height_arr[hr, hc].astype("float64")
        hv[hv == h_nodata] = np.nan
        sv = soil_arr[:, hr, hc]
        keep = ~np.isnan(hv) | ((sv[0] != NODATA) & (sv[0] != 0))   # drop open sea / no data
        if not keep.any():
            continue
        sid = stand_ids[stand_idx[rows, cols]]
        sv = np.where(sv == NODATA, -1, sv.astype("int16"))
        df = pd.DataFrame({
            "s2_row": rows, "s2_col": cols, "x": x, "y": y,
            "id": pd.array(np.where(sid > 0, sid, -1), dtype="Int64"),
            "height": hv,
            "soil_group_id": pd.array(sv[0], dtype="Int64"),
            "soil_moisture": pd.array(sv[1], dtype="Int64"),
            "soil_base": pd.array(sv[2], dtype="Int64"),
        })[keep]
        for c in ["id", "soil_group_id", "soil_moisture", "soil_base"]:
            df[c] = df[c].mask(df[c] == -1)
        df.insert(df.columns.get_loc("soil_moisture"), "soil_group", df["soil_group_id"].map(group_names))
        df.to_csv(OUT_PIXELS, mode="a", header=(n_rows == 0), index=False, float_format="%.2f")
        n_rows += len(df)

    print(f"Saved {OUT_PIXELS}: {n_rows:,} pixels, {OUT_PIXELS.stat().st_size / 1e9:.1f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true", help="only download the soil map")
    args = ap.parse_args()

    download_soil_map()
    if args.download_only:
        return

    OUT.mkdir(exist_ok=True)
    lut = pd.read_csv(LOOKUP, keep_default_na=False, dtype=str)
    group_names = dict(zip(lut["group_id"].astype(int), lut["group"]))
    with rasterio.open(HEIGHT) as ref:
        grid = ref.profile.copy()
        bounds = ref.bounds

    soil = soil_groups(lut, bounds)
    soil_raster(soil, grid)
    stands = stand_table(grid, group_names)
    pixel_table(stands, group_names)


if __name__ == "__main__":
    main()
