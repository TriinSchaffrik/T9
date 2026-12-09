import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / "output" / "combined" / "subregions1-3_parcels_s2_registry_soil_height.csv"
OUT_DIR = ROOT / "output" / "combined"
OUT_CSV = OUT_DIR / "subregions1-3_parcels_s2_soil_chm_v2.csv"

MIN_OVERLAP_SHARE = 0.5
MIN_SUMMER_NDVI = 0.5
SUMMER_WINDOWS = ["2025_06_10", "2025_06_20", "2025_06_30", "2025_07_10", "2025_07_20",
                  "2025_07_30", "2025_08_09", "2025_08_19", "2025_08_29"]
OVERSAMPLE = {"MUU": 500}
NOT_FEATURES = ["id", "split", "spatial_block", "target", "sample_weight"]
OTHER_CLASS = "MUU"

KEY_COLS_DROP = ["x", "y", "subregion"]

BLOCK_SIZE_M = 5000
N_FOLDS = 20
FOLD_PARTS = {"train": range(0, 14), "val": range(14, 17), "test": range(17, 20)}
SEED = 42

S2_VARIABLES = [
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE",
]
S2_STAT = "median"
S2_WINDOWS = [
    "2025_01_31", "2025_02_10", "2025_02_20", "2025_03_02", "2025_03_12",
    "2025_03_22",  # not in TreeSpecies, complete here
    "2025_04_01", "2025_04_11", "2025_04_21", "2025_05_01", "2025_05_11",
    "2025_05_21", "2025_05_31", "2025_06_10", "2025_06_20", "2025_06_30",
    "2025_07_10", "2025_07_20", "2025_07_30", "2025_08_09", "2025_08_19",
    "2025_08_29", "2025_09_08", "2025_09_18", "2025_09_28", "2025_10_08",
    "2025_10_18",
]
S2_RE = re.compile(r"^(?P<var>.+)_(?P<stat>mean|median)_(?P<date>\d{4}_\d{2}_\d{2})$")

DUPLICATE_COLS = [
    "soil_group_id",  # same information as soil_group
    "chm_year",       # same information as chm_source
]

HEIGHT_COLS = [
    "height_mean", "height_median", "height_std",
    "height_min", "height_max", "height_pixel_count",
]

CATEGORICAL_COLS = ["soil_group", "chm_source"]


def drop_missing_registry(df: pd.DataFrame) -> pd.DataFrame:
    """Drop parcels that were not matched to a forest register stand."""
    missing = df["reg_id"].isna()
    print(f"[1 registry] dropping {missing.sum()} parcels without register data:")
    print(df.loc[missing, ["id", "subregion", "target"]].to_string(index=False))
    return df.loc[~missing].reset_index(drop=True)


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop parcels with an unreliable label."""
    mismatch = (df["target"] != OTHER_CLASS) & (df["reg_peapuuliik_kood"] != df["target"])
    low_overlap = df["reg_overlap_share_parcel"] < MIN_OVERLAP_SHARE
    print(f"[2 labels] register main species != target: {mismatch.sum()} "
          f"{df.loc[mismatch, 'target'].value_counts().to_dict()}")
    print(f"[2 labels] overlap with register stand < {MIN_OVERLAP_SHARE}: {low_overlap.sum()} "
          f"{df.loc[low_overlap, 'target'].value_counts().to_dict()}")
    drop = mismatch | low_overlap
    print(f"[2 labels] dropping {drop.sum()} parcels")
    return df.loc[~drop].reset_index(drop=True)


def spatial_split(df: pd.DataFrame) -> pd.DataFrame:
    """Whole 5 km blocks to train/val/test, stratified by target."""
    df = df.copy()
    gx = (df["x"] // BLOCK_SIZE_M).astype(int)
    gy = (df["y"] // BLOCK_SIZE_M).astype(int)
    df["spatial_block"] = gx.astype(str) + "_" + gy.astype(str)

    fold_to_part = {f: part for part, folds in FOLD_PARTS.items() for f in folds}
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    df["split"] = ""
    for fold, (_, idx) in enumerate(sgkf.split(df, df["target"], groups=df["spatial_block"])):
        df.loc[df.index[idx], "split"] = fold_to_part[fold]

    counts = pd.crosstab(df["target"], df["split"])[["train", "val", "test"]]
    print(f"[7 split] {df['spatial_block'].nunique()} blocks of {BLOCK_SIZE_M // 1000} km; "
          f"parcels per part: {df['split'].value_counts()[['train', 'val', 'test']].to_dict()}")
    print((counts.div(counts.sum(axis=1), axis=0) * 100).round(1)
          .assign(n=counts.sum(axis=1)).to_string())
    assert df.groupby("spatial_block")["split"].nunique().max() == 1
    return df


def drop_low_summer_ndvi(df: pd.DataFrame) -> pd.DataFrame:
    """Drop parcels that do not look like a closed stand in summer 2025."""
    ndvi = df[[f"NDVI_median_{w}" for w in SUMMER_WINDOWS]].median(axis=1)
    low = ndvi < MIN_SUMMER_NDVI
    print(f"[2 labels] summer NDVI < {MIN_SUMMER_NDVI}: dropping {low.sum()} parcels "
          f"{df.loc[low, 'target'].value_counts().to_dict()}")
    return df.loc[~low].reset_index(drop=True)


def fill_with_train_median(df: pd.DataFrame) -> pd.DataFrame:
    """Empty feature values -> column median of the train rows."""
    df = df.copy()
    features = [c for c in df.columns if c not in NOT_FEATURES]
    medians = df.loc[df["split"] == "train", features].median()
    n_empty = int(df[features].isna().sum().sum())
    df[features] = df[features].fillna(medians)
    print(f"[8 fill] filled {n_empty:,} empty values with train medians; "
          f"left empty: {int(df[features].isna().sum().sum())}")
    return df


def oversample_train(df: pd.DataFrame) -> pd.DataFrame:
    """TreeSpecies manual_oversample, train rows only."""
    train = df["split"] == "train"
    parts = [df.loc[~train]]
    for cls, group in df.loc[train].groupby("target"):
        n = OVERSAMPLE.get(cls, len(group))
        if n > len(group):
            print(f"[9 oversample] {cls} in train: {len(group)} -> {n} rows "
                  f"({group.sample(n=n, replace=True, random_state=SEED)['id'].nunique()} "
                  "different parcels)")
            group = group.sample(n=n, replace=True, random_state=SEED)
        parts.append(group)
    return pd.concat(parts).reset_index(drop=True)


def add_class_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Balanced class weights from the train class counts."""
    df = df.copy()
    counts = df.loc[df["split"] == "train", "target"].value_counts()
    weights = counts.sum() / (len(counts) * counts)
    df["sample_weight"] = df["target"].map(weights)
    print(f"[10 weights] {weights.round(3).to_dict()}")
    return df


def drop_columns(df: pd.DataFrame, cols: list[str], label: str) -> pd.DataFrame:
    """Drop the listed columns."""
    present = [c for c in cols if c in df.columns]
    print(f"[{label}] dropping {len(present)} columns: {', '.join(present)}")
    return df.drop(columns=present)


def select_sentinel2(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the TreeSpecies variables and windows (+ 03-22), median only."""
    s2 = [c for c in df.columns if S2_RE.match(c)]
    keep = {f"{v}_{S2_STAT}_{w}" for v in S2_VARIABLES for w in S2_WINDOWS}
    missing = keep - set(s2)
    if missing:
        raise ValueError(f"expected Sentinel-2 columns not in the table: {sorted(missing)}")
    drop = [c for c in s2 if c not in keep]
    print(f"[6 sentinel2] keeping {len(keep)} of {len(s2)} columns "
          f"({len(S2_VARIABLES)} variables x {len(S2_WINDOWS)} windows, {S2_STAT}); "
          f"dropping {len(drop)}")
    return df.drop(columns=drop)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode text codes.

    A missing category gives all-zero dummies (no imputation).
    """
    before = df.shape[1]
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=int)
    print(f"[5 encode] one-hot {len(CATEGORICAL_COLS)} columns -> "
          f"{df.shape[1] - before + len(CATEGORICAL_COLS)} dummy columns")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-input", action="store_true",
                    help="do not delete the version 1 table afterwards")
    args = ap.parse_args()

    df = pd.read_csv(IN_CSV, low_memory=False)
    print(f"loaded {df.shape[0]:,} rows x {df.shape[1]:,} columns")

    df = drop_missing_registry(df)
    df = clean_labels(df)
    df = drop_low_summer_ndvi(df)
    registry = [c for c in df.columns if c.startswith("reg_")]
    df = drop_columns(df, registry, "3 registry")
    df = drop_columns(df, DUPLICATE_COLS, "3 duplicates")
    df = spatial_split(df)  # needs x, y: before the keys are dropped
    df = drop_columns(df, KEY_COLS_DROP, "3 keys")
    df = drop_columns(df, HEIGHT_COLS, "4 height")
    df = encode_categoricals(df)
    df = select_sentinel2(df)
    df = fill_with_train_median(df)
    df = oversample_train(df)
    df = add_class_weights(df)
    first = ["id", "split", "spatial_block", "target", "sample_weight"]
    df = df[first + [c for c in df.columns if c not in first]]

    print(f"target: {df['target'].value_counts().to_dict()}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {df.shape[0]:,} rows x {df.shape[1]:,} columns -> {OUT_CSV.relative_to(ROOT)}")

    # keep only one combined table: version 1 is an intermediate file
    if not args.keep_input:
        IN_CSV.unlink()
        print(f"deleted {IN_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
