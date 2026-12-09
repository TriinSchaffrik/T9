import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterstats import zonal_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soil_codes import match_code  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
PARCELS = DATA / "final_split_clean.gpkg"
S2_CSV = BASE / "output" / "sentinel2" / "all_all_sentinel2_10day_timeseries.csv"
REGISTRY_CSV = BASE / "output" / "forest_registry" / "parcel_registry.csv"
HEIGHT = DATA / "H_20_21_22_23.tif"
CHM_FILES = [DATA / "chm" / f for f in ["CHM_2020_suvi.tif", "CHM_2022_suvi.tif", "CHM_2023_suvi.tif"]]  # oldest first
SOIL_MAP = DATA / "maaruum_soilmap_download" / "extracted" / "Mullakaart.gdb"
LOOKUP = DATA / "soil_siffer_groups.csv"

OUT_DIR = BASE / "output" / "combined"
OUT = OUT_DIR / "subregions1-3_parcels_s2_registry_soil_height.csv"

SUBREGIONS = ["Subregion1", "Subregion2", "Subregion3"]
ID_COL, TARGET_COL, DATE_COL = "id", "target", "date_from"


def long_to_wide(df, ts_feature_cols):
    """TreeSpecies src/preprocessing/timeseries.py::long_to_wide (labels merged separately)."""
    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL]).dt.strftime("%Y_%m_%d")
    dup = df.duplicated(subset=[ID_COL, DATE_COL], keep=False)
    if dup.any():
        raise ValueError(f"{dup.sum()} duplicate ({ID_COL}, {DATE_COL}) rows")
    wide = df.pivot_table(index=ID_COL, columns=DATE_COL, values=ts_feature_cols, aggfunc="first")
    # column order: window by window, features in download order
    wide = wide.reindex(columns=sorted(wide.columns, key=lambda c: (c[1], ts_feature_cols.index(c[0]))))
    wide.columns = [f"{feat}_{date}" for feat, date in wide.columns]
    return wide.reset_index()


def parcels_table():
    g = gpd.read_file(PARCELS)
    g = g[g["subregion"].isin(SUBREGIONS)].to_crs(3301)
    # subregions overlap: one row per parcel, list every subregion it belongs to
    subs = g.groupby("id_left")["subregion"].agg(lambda s: ";".join(sorted(set(s))))
    g = g.drop_duplicates("id_left").rename(columns={"id_left": ID_COL})
    g[ID_COL] = g[ID_COL].astype("int64")
    g["subregion"] = g[ID_COL].map(subs.set_axis(subs.index.astype("int64")))
    c = g.geometry.centroid
    g["x"] = c.x.round(2)
    g["y"] = c.y.round(2)
    g["parcel_area_m2"] = g.area.round(1)
    return g[["x", "y", ID_COL, "subregion", TARGET_COL, "parcel_area_m2", "geometry"]].reset_index(drop=True)


def height_table(g):
    with rasterio.open(HEIGHT) as src:
        nodata = src.nodata
    stats = pd.DataFrame(zonal_stats(g, HEIGHT, stats=["mean", "median", "std", "min", "max", "count"],
                                     nodata=nodata, all_touched=False))
    # rasterstats has its own key order, so rename by key
    h = stats.rename(columns={k: f"height_{k}" for k in ["mean", "median", "std", "min", "max"]})
    h = h.rename(columns={"count": "height_pixel_count"})
    h = h[["height_mean", "height_median", "height_std", "height_min", "height_max", "height_pixel_count"]]
    h.loc[h["height_pixel_count"] == 0, "height_pixel_count"] = np.nan
    h.insert(0, ID_COL, g[ID_COL].values)
    return h


def chm_table(g):
    """Canopy height statistics per parcel from the 4 m CHM scans; a parcel on two scans takes the one covering more of it."""
    stat_names = ["mean", "median", "std", "min", "max", "percentile_95", "count"]
    best = None
    for f in CHM_FILES:  # oldest first, so a newer scan wins ties (>=)
        with rasterio.open(f) as src:
            nodata, bounds = src.nodata, src.bounds
        b = g.bounds
        inside = ((b.maxx > bounds.left) & (b.minx < bounds.right)
                  & (b.maxy > bounds.bottom) & (b.miny < bounds.top)).to_numpy()
        st = pd.DataFrame(zonal_stats(g[inside], f, stats=stat_names, nodata=nodata, all_touched=False),
                          index=g.index[inside])
        st = st.reindex(g.index)
        st["count"] = st["count"].fillna(0)
        st["chm_source"] = f.stem
        print(f"  {f.stem}: {int((st['count'] > 0).sum()):,} parcels", flush=True)
        if best is None:
            best = st
        else:
            take = (st["count"] >= best["count"]) & (st["count"] > 0)
            best = best.where(~take, st)
    c = best.rename(columns={k: f"chm_{k}" for k in ["mean", "median", "std", "min", "max"]})
    c = c.rename(columns={"percentile_95": "chm_p95", "count": "chm_pixel_count"})
    c.loc[c["chm_pixel_count"] == 0, ["chm_pixel_count", "chm_source"]] = np.nan
    c["chm_year"] = c["chm_source"].str.extract(r"(\d{4})", expand=False).astype("Int64")
    num = ["chm_mean", "chm_median", "chm_std", "chm_min", "chm_max", "chm_p95"]
    c[num] = c[num].astype(float).round(2)
    c = c[num + ["chm_pixel_count", "chm_source", "chm_year"]]
    c.insert(0, ID_COL, g[ID_COL].values)
    return c


def soil_table(g):
    lut = pd.read_csv(LOOKUP, keep_default_na=False, dtype=str)
    codes = set(lut["siffer"])
    soil = gpd.read_file(SOIL_MAP, bbox=tuple(g.total_bounds), columns=["Siffer", "Sif1"])
    soil = soil[soil.geometry.notna()].copy()
    raw = soil["Sif1"].where(soil["Sif1"].fillna("").str.strip() != "", soil["Siffer"])
    soil["siffer"] = raw.map(lambda r: match_code(r, codes))
    soil = soil.merge(lut[["siffer", "group_id", "group", "moisture", "base_status"]], on="siffer", how="left")
    soil["geometry"] = soil.geometry.make_valid()
    print(f"  soil polygons in area: {len(soil):,}", flush=True)

    ov = gpd.overlay(g[[ID_COL, "geometry"]], soil[["group_id", "group", "moisture", "base_status", "geometry"]],
                     how="intersection", keep_geom_type=True)
    ov["a"] = ov.area
    ov = ov[ov["a"] > 0]

    grp = ov[ov["group_id"].fillna("") != ""].groupby([ID_COL, "group_id", "group"], as_index=False)["a"].sum()
    top = grp.sort_values("a").groupby(ID_COL).tail(1)
    top = top.rename(columns={"group_id": "soil_group_id", "group": "soil_group", "a": "_a_top"})

    def wmean(col):
        d = ov[ov[col].fillna("") != ""].assign(v=lambda x: x[col].astype(float))
        return (d["v"] * d["a"]).groupby(d[ID_COL]).sum() / d["a"].groupby(d[ID_COL]).sum()

    out = pd.DataFrame({ID_COL: g[ID_COL]})
    out = out.merge(top[[ID_COL, "soil_group_id", "soil_group", "_a_top"]], on=ID_COL, how="left")
    out["soil_group_id"] = out["soil_group_id"].astype("Int64")
    out["soil_group_share"] = (out.pop("_a_top") / out[ID_COL].map(g.set_index(ID_COL).area)).round(3)
    out["soil_moisture"] = out[ID_COL].map(wmean("moisture")).round(3)
    out["soil_base"] = out[ID_COL].map(wmean("base_status")).round(3)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Parcels...", flush=True)
    g = parcels_table()

    print("Sentinel-2...", flush=True)
    s2 = pd.read_csv(S2_CSV)
    s2[ID_COL] = s2[ID_COL].astype("int64")
    g = g[g[ID_COL].isin(set(s2[ID_COL]))].reset_index(drop=True)
    s2 = s2[s2[ID_COL].isin(set(g[ID_COL]))]
    ts_cols = [c for c in s2.columns
               if c not in {ID_COL, TARGET_COL, "date_from", "date_to", "split", "subregion"}
               and pd.api.types.is_numeric_dtype(s2[c])]
    s2_wide = long_to_wide(s2, ts_cols)
    del s2
    print(f"  parcels: {len(g):,} | Sentinel-2 columns: {s2_wide.shape[1] - 1}", flush=True)

    print("Forest register...", flush=True)
    reg = pd.read_csv(REGISTRY_CSV, low_memory=False)
    reg = reg.drop(columns=["peapuuliik", TARGET_COL, "parcel_area", "sys_id"], errors="ignore")
    reg = reg.rename(columns={"overlap_share_parcel": "reg_overlap_share_parcel",
                              "overlap_share_reg": "reg_overlap_share_stand",
                              "n_reg_stands_overlapping": "reg_n_stands_overlapping",
                              "same_id": "reg_same_id", "reg_reg_area": "reg_area_m2",
                              "composition_layer": "reg_composition_layer"})
    reg = reg.rename(columns={c: f"reg_{c}" for c in reg.columns if c.startswith(("liik_", "osakaal_"))})

    print("Height...", flush=True)
    h = height_table(g)

    print("Canopy height model (CHM)...", flush=True)
    chm = chm_table(g)

    print("Soil...", flush=True)
    s = soil_table(g)

    out = (g.drop(columns="geometry")
            .merge(reg, on=ID_COL, how="left")
            .merge(s, on=ID_COL, how="left")
            .merge(h, on=ID_COL, how="left")
            .merge(chm, on=ID_COL, how="left")
            .merge(s2_wide, on=ID_COL, how="left"))
    assert len(out) == len(g) and out[ID_COL].is_unique
    out.to_csv(OUT, index=False)

    print("\nDONE")
    print(f"Rows: {len(out):,} | columns: {out.shape[1]:,}")
    print(out.groupby(out["subregion"].str.split(";").str[0])[ID_COL].size().to_string())
    for col in ["reg_id", "soil_group", "height_mean", "chm_mean", "NDVI_mean_2025_07_10"]:
        if col in out:
            print(f"missing {col}: {out[col].isna().sum():,}")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
