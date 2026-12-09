import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as pp  # noqa: E402

ROOT = pp.ROOT
OUT = ROOT / "output" / "feature_importance" / "feature_set_comparison.csv"
SEEDS = [1, 2, 3]

EXTRA_WINDOWS = ["2025_01_01", "2025_01_11", "2025_10_28", "2025_11_07",
                 "2025_11_17", "2025_11_27", "2025_12_17"]


def s2_cols(variables, stats, windows):
    return [f"{v}_{s}_{w}" for v in variables for s in stats for w in windows]


def main() -> None:
    df = pd.read_csv(pp.IN_CSV, low_memory=False)
    df = pp.drop_missing_registry(df)
    df = pp.clean_labels(df)
    df = pp.spatial_split(df)
    df = pp.encode_categoricals(df)

    all_s2 = [c for c in df.columns if pp.S2_RE.match(c)]
    other = ([c for c in df.columns if c.startswith("soil_") or c.startswith("chm_")]
             + ["parcel_area_m2"])
    other = [c for c in other if c not in pp.DUPLICATE_COLS]
    base = s2_cols(pp.S2_VARIABLES, ["median"], pp.S2_WINDOWS)

    sets = {
        "base (current table)": base,
        "+ mean statistic": base + s2_cols(pp.S2_VARIABLES, ["mean"], pp.S2_WINDOWS),
        "+ extra windows (Jan, Oct 28 - Dec)":
            base + s2_cols(pp.S2_VARIABLES, ["median"], EXTRA_WINDOWS),
        "all Sentinel-2 columns": all_s2,
    }

    classes = sorted(df["target"].unique())
    to_int = {c: i for i, c in enumerate(classes)}
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    y_tr, y_va = tr["target"].map(to_int).values, va["target"].map(to_int).values
    w_tr = compute_sample_weight("balanced", y_tr)
    print(f"train {len(tr):,}  val {len(va):,}")

    rows = []
    for name, s2 in sets.items():
        feats = other + s2
        scores = []
        for seed in SEEDS:
            model = XGBClassifier(
                n_estimators=1000, learning_rate=0.1, max_depth=6, subsample=0.8,
                colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=seed,
                eval_metric="mlogloss", early_stopping_rounds=50,
            )
            X_tr, X_va = tr[feats].astype("float32"), va[feats].astype("float32")
            model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
            scores.append(f1_score(y_va, model.predict(X_va), average="macro"))
        rows.append({"feature_set": name, "n_features": len(feats),
                     "val_macro_f1_mean": np.mean(scores), "val_macro_f1_std": np.std(scores)})
        print(f"{name:45s} {len(feats):5d} features  macro F1 {np.mean(scores):.4f} "
              f"± {np.std(scores):.4f}", flush=True)

    res = pd.DataFrame(rows)
    res["vs_base"] = res["val_macro_f1_mean"] - res.loc[0, "val_macro_f1_mean"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
