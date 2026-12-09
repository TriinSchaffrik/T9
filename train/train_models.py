import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "output" / "combined" / "subregions1-3_parcels_s2_soil_chm_v2.csv"
OUT_DIR = ROOT / "output" / "models"

SEED = 42
NOT_FEATURES = ["id", "split", "spatial_block", "target", "sample_weight"]
CLASSES = ["HB", "KS", "KU", "LM", "LV", "MA", "MUU"]

# TreeSpecies EXP032 / EXP038
FLAT_OVERSAMPLE = {"MUU": 500}
STAGE1_OVERSAMPLE = {"MUU": 500}
SPECIES_OVERSAMPLE = {"HB": 1200, "LM": 1200, "KU": 1600, "LV": 2000, "MUU": 500}
GROUP_MAP = {"KU": "CONIFER", "MA": "CONIFER", "HB": "DECIDUOUS", "KS": "DECIDUOUS",
             "LM": "DECIDUOUS", "LV": "DECIDUOUS", "MUU": "MUU"}
CONIFER = {"KU", "MA"}
DECIDUOUS = {"HB", "KS", "LM", "LV"}
REST_OF_DECIDUOUS = {"HB", "KS", "LM"}


def make_model(name: str):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=400, max_depth=None, min_samples_leaf=2,
                                      random_state=SEED, n_jobs=-1)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                             random_state=SEED, n_jobs=-1)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=400, max_depth=6, num_leaves=63, learning_rate=0.1,
                              random_state=SEED, n_jobs=-1, verbose=-1)
    if name == "CatBoost":
        return CatBoostClassifier(iterations=400, depth=6, learning_rate=0.1,
                                  random_seed=SEED, thread_count=-1, verbose=0,
                                  allow_writing_files=False)
    raise ValueError(name)


MODELS = ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]


# helpers
def oversample(X: pd.DataFrame, y: pd.Series, strategy: dict) -> tuple[pd.DataFrame, pd.Series]:
    """TreeSpecies manual_oversample: classes below their target count are drawn with
    replacement up to it; others are kept as they are."""
    parts = []
    for cls, idx in y.groupby(y).groups.items():
        n = strategy.get(cls, len(idx))
        if n > len(idx):
            idx = pd.Series(idx).sample(n=n, replace=True, random_state=SEED).values
        parts.append(idx)
    idx = np.concatenate(parts)
    idx = pd.Series(idx).sample(frac=1, random_state=SEED).values
    return X.loc[idx], y.loc[idx]


class Stage:
    """One classifier with its own label encoding and balanced sample weights."""

    def __init__(self, model_name: str):
        self.model = make_model(model_name)
        self.le = LabelEncoder()

    def fit(self, X, y, sample_weight=None):
        y_enc = self.le.fit_transform(y)
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y_enc)
        self.model.fit(X.values, y_enc, sample_weight=np.asarray(sample_weight))
        return self

    def predict(self, X):
        pred = np.asarray(self.model.predict(X.values)).ravel().astype(int)
        return self.le.inverse_transform(pred)


# TreeSpecies signature features
def add_signature_features(X: pd.DataFrame) -> pd.DataFrame:
    """The 18 TreeSpecies features (EXP038 add_species_signature_features), with
    `_median` instead of `_mean` and CHM instead of the KAUR height map."""
    X = X.copy()

    def m(*cols):
        return X[[c.replace("_mean_", "_median_") for c in cols]].mean(axis=1)

    def d(late, early):
        return X[late.replace("_mean_", "_median_")] - X[early.replace("_mean_", "_median_")]

    X["HB_height_index"] = X["chm_max"] + X["chm_std"]
    X["HB_height_product"] = X["chm_max"] * X["chm_std"]
    X["HB_structure_ratio"] = X["chm_std"] / (X["chm_mean"] + 1)
    X["HB_spring_index"] = m("NDVI_mean_2025_05_01", "NDMI_mean_2025_05_01", "NBR_mean_2025_05_01")
    X["HB_autumn_ndre"] = m("NDRE_mean_2025_09_28", "NDRE_mean_2025_10_08", "NDRE_mean_2025_10_18")
    X["KS_moisture_index"] = m("NDMI_mean_2025_09_28", "NDRE_mean_2025_09_28", "B11_mean_2025_09_28")
    X["KU_winter_index"] = m("B11_mean_2025_02_20", "B12_mean_2025_02_20", "NDVI_mean_2025_02_20")
    X["KU_autumn_index"] = m("NDRE_mean_2025_09_28", "NDVI_mean_2025_10_18", "NDMI_mean_2025_09_28")
    X["LM_autumn_index"] = m("NDRE_mean_2025_09_28", "NDVI_mean_2025_09_28", "B8_mean_2025_09_28",
                             "B7_mean_2025_09_28")
    X["LV_july_index"] = m("B6_mean_2025_07_20", "B7_mean_2025_07_20", "B8_mean_2025_07_20",
                           "B8A_mean_2025_07_20")
    X["LV_july_swir_index"] = m("B11_mean_2025_07_20", "B12_mean_2025_07_20")
    X["MA_spring_nir"] = m("B8_mean_2025_05_01", "B8A_mean_2025_05_01", "B6_mean_2025_05_01",
                           "NDVI_mean_2025_05_01")
    X["NDVI_change_spring"] = d("NDVI_mean_2025_05_21", "NDVI_mean_2025_04_11")
    X["NDVI_change_summer"] = d("NDVI_mean_2025_07_20", "NDVI_mean_2025_05_21")
    X["NDVI_change_autumn"] = d("NDVI_mean_2025_10_18", "NDVI_mean_2025_09_08")
    X["NDRE_change_autumn"] = d("NDRE_mean_2025_10_18", "NDRE_mean_2025_09_08")
    X["NDMI_change_autumn"] = d("NDMI_mean_2025_10_18", "NDMI_mean_2025_09_08")
    X["NBR_change_autumn"] = d("NBR_mean_2025_10_18", "NBR_mean_2025_09_08")
    return X


# set-ups
def fit_flat(model_name, X, y, w):
    return Stage(model_name).fit(X, y, w)


def predict_flat(m, X):
    return m.predict(X)


def fit_hierarchical(model_name, X, y):
    """TreeSpecies train_hierarchical: every stage is trained on rows with that true label."""
    m = {}
    yg = y.map(GROUP_MAP)
    m["stage1"] = Stage(model_name).fit(*oversample(X, yg, STAGE1_OVERSAMPLE))

    mask = y.isin(CONIFER)
    m["stage2a"] = Stage(model_name).fit(*oversample(X[mask], y[mask], SPECIES_OVERSAMPLE))

    mask = y.isin(DECIDUOUS)
    y_lv = y[mask].where(y[mask] == "LV", "REST")
    m["stage2bi"] = Stage(model_name).fit(
        *oversample(X[mask], y_lv, {"LV": SPECIES_OVERSAMPLE["LV"]}))

    mask = y.isin(REST_OF_DECIDUOUS)
    m["stage2bii"] = Stage(model_name).fit(*oversample(X[mask], y[mask], SPECIES_OVERSAMPLE))
    return m


def predict_hierarchical(m, X):
    """Routes each parcel by its predicted group, as TreeSpecies predict_hierarchical."""
    pred = np.empty(len(X), dtype=object)
    group = m["stage1"].predict(X)

    con = group == "CONIFER"
    if con.any():
        pred[con] = m["stage2a"].predict(X[con])

    dec = np.where(group == "DECIDUOUS")[0]
    if len(dec):
        lv = m["stage2bi"].predict(X.iloc[dec])
        pred[dec[lv == "LV"]] = "LV"
        rest = dec[lv != "LV"]
        if len(rest):
            pred[rest] = m["stage2bii"].predict(X.iloc[rest])

    pred[group == "MUU"] = "MUU"
    return pred


# main
def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TABLE)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    print(f"{len(df):,} rows, {len(features)} features")

    # flat: the table's rows (MUU oversampled in train) and weights
    train_rows = df[df["split"] == "train"]
    val_rows = df[df["split"] == "val"]
    test_rows = df[df["split"] == "test"]
    trainval_rows = pd.concat([train_rows, val_rows])
    # train+val refit: balanced weights recomputed on the combined rows
    trainval_w = compute_sample_weight("balanced", trainval_rows["target"])

    # hierarchical: original parcels (the oversampling is per stage)
    orig = df.drop_duplicates("id")
    Xh = add_signature_features(orig[features]).set_index(orig.index)
    yh = orig["target"]
    h_train, h_val = orig["split"] == "train", orig["split"] == "val"
    h_trainval = h_train | h_val
    h_test = orig["split"] == "test"

    runs = []  # (setup, phase, fit_fn, predict_fn, fit_args, X_eval, y_eval)
    for phase in ["val", "test"]:
        if phase == "val":
            flat_fit = (train_rows[features], train_rows["target"], train_rows["sample_weight"])
            flat_eval = (val_rows[features], val_rows["target"])
            h_fit = (Xh[h_train], yh[h_train])
            h_eval = (Xh[h_val], yh[h_val])
        else:
            flat_fit = (trainval_rows[features], trainval_rows["target"], trainval_w)
            flat_eval = (test_rows[features], test_rows["target"])
            h_fit = (Xh[h_trainval], yh[h_trainval])
            h_eval = (Xh[h_test], yh[h_test])
        runs.append(("flat", phase, fit_flat, predict_flat, flat_fit, *flat_eval))
        runs.append(("hierarchical", phase, fit_hierarchical, predict_hierarchical, h_fit, *h_eval))

    results, per_class, cms = [], [], []
    for setup, phase, fit_fn, pred_fn, fit_args, X_eval, y_eval in runs:
        for name in MODELS:
            t0 = time.time()
            model = fit_fn(name, *fit_args)
            y_pred = pred_fn(model, X_eval)
            secs = time.time() - t0
            s = scores(y_eval, y_pred)
            results.append({"phase": phase, "setup": setup, "model": name, **s,
                            "n_eval": len(y_eval), "seconds": round(secs)})
            f1s = f1_score(y_eval, y_pred, average=None, labels=CLASSES, zero_division=0)
            per_class.append({"phase": phase, "setup": setup, "model": name,
                              **dict(zip(CLASSES, f1s))})
            cm = pd.DataFrame(confusion_matrix(y_eval, y_pred, labels=CLASSES),
                              index=CLASSES, columns=CLASSES)
            cms.append(cm.rename_axis("true").reset_index()
                       .assign(phase=phase, setup=setup, model=name))
            print(f"{phase:4s} {setup:12s} {name:12s} acc {s['accuracy']:.4f}  "
                  f"macro F1 {s['macro_f1']:.4f}  kappa {s['kappa']:.4f}  ({secs:.0f} s)",
                  flush=True)

    pd.DataFrame(results).to_csv(OUT_DIR / "results.csv", index=False)
    pd.DataFrame(per_class).to_csv(OUT_DIR / "per_class_f1.csv", index=False)
    pd.concat(cms).to_csv(OUT_DIR / "confusion_matrices.csv", index=False)

    pd.set_option("display.width", 200)
    res = pd.DataFrame(results)
    pc = pd.DataFrame(per_class)
    for phase in ["val", "test"]:
        print(f"\n=== {phase} ===")
        r = res[res.phase == phase].drop(columns="phase")
        print(r.sort_values("macro_f1", ascending=False).to_string(index=False, float_format="%.4f"))
        print(pc[pc.phase == phase].drop(columns="phase").to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
