from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "output" / "combined" / "subregions1-3_parcels_s2_soil_chm_v2.csv"
OUT = ROOT / "output" / "feature_importance" / "drop_column_soil.csv"

NOT_FEATURES = ["id", "split", "spatial_block", "target", "sample_weight"]
SEEDS = [42, 7, 2024]


def fit_score(X_tr, y_tr, X_va, y_va, seed) -> tuple[float, np.ndarray]:
    model = XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=seed,
        eval_metric="mlogloss", early_stopping_rounds=50,
    )
    model.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr),
              eval_set=[(X_va, y_va)], verbose=False)
    pred = model.predict(X_va)
    return f1_score(y_va, pred, average="macro"), f1_score(y_va, pred, average=None, labels=range(7))


def main() -> None:
    df = pd.read_csv(TABLE, low_memory=False)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    classes = sorted(df["target"].unique())
    to_int = {c: i for i, c in enumerate(classes)}
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    X_tr, y_tr = train[features].astype("float32"), train["target"].map(to_int).values
    X_va, y_va = val[features].astype("float32"), val["target"].map(to_int).values

    soil = [c for c in features if c.startswith("soil_")]
    soil_groups = [c for c in soil if c.startswith("soil_group_") and c != "soil_group_share"]
    experiments = {"none (all features)": []}
    experiments["all soil columns"] = soil
    experiments["all soil-group 0/1 columns"] = soil_groups
    experiments["soil_moisture + soil_base"] = ["soil_moisture", "soil_base"]
    for c in soil:
        experiments[c] = [c]

    rows = []
    for name, drop in experiments.items():
        keep = [c for c in features if c not in drop]
        for seed in SEEDS:
            macro, per_class = fit_score(X_tr[keep], y_tr, X_va[keep], y_va, seed)
            rows.append({"dropped": name, "n_dropped": len(drop), "seed": seed, "macro_f1": macro,
                         **{f"f1_{c}": f for c, f in zip(classes, per_class)}})
            print(f"{name:35s} seed {seed:5d}  macro F1 {macro:.4f}", flush=True)

    res = pd.DataFrame(rows)
    base = res[res.dropped == "none (all features)"].set_index("seed")
    f1_cols = [c for c in res.columns if c.startswith("f1_") or c == "macro_f1"]
    for c in f1_cols:   # paired drop: baseline with the same seed minus this model
        res[f"drop_{c}"] = res.seed.map(base[c]) - res[c]
    summary = res.groupby(["dropped", "n_dropped"], sort=False).agg(
        macro_f1=("macro_f1", "mean"),
        f1_drop_mean=("drop_macro_f1", "mean"), f1_drop_std=("drop_macro_f1", "std"),
        **{f"drop_{c}": (f"drop_f1_{c}", "mean") for c in classes},
    ).reset_index()
    summary.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
