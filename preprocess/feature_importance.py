import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "output" / "combined" / "subregions1-3_parcels_s2_soil_chm_v2.csv"
OUT_DIR = ROOT / "output" / "feature_importance"

NOT_FEATURES = ["id", "split", "spatial_block", "target", "sample_weight"]
S2_RE = re.compile(r"^(?P<var>.+)_(?P<stat>mean|median)_(?P<date>\d{4}_\d{2}_\d{2})$")
N_REPEATS = 5
SEED = 42


def load() -> pd.DataFrame:
    return pd.read_csv(TABLE, low_memory=False)


def column_groups(features: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}

    def add(name, col):
        groups.setdefault(name, []).append(col)

    for c in features:
        m = S2_RE.match(c)
        if m:
            add(f"S2 variable: {m['var']}", c)
            add(f"S2 window: {m['date'].replace('_', '-')}", c)
            add(f"S2 statistic: {m['stat']}", c)
        elif c.startswith("soil_"):
            add("soil (all)", c)
        elif c.startswith("chm_"):
            add("CHM (all)", c)
        else:
            add(c, c)
    return groups


def macro_f1(model, X, y) -> float:
    return f1_score(y, model.predict(X), average="macro")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    features = [c for c in df.columns if c not in NOT_FEATURES]
    classes = sorted(df["target"].unique())
    to_int = {c: i for i, c in enumerate(classes)}

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    X_tr, y_tr = train[features].astype("float32"), train["target"].map(to_int).values
    X_va, y_va = val[features].astype("float32"), val["target"].map(to_int).values
    print(f"train {len(train):,}  val {len(val):,}  features {len(features):,}")

    # share of empty values per column
    df[features].isna().mean().rename("missing_share").sort_values(ascending=False) \
        .to_csv(OUT_DIR / "missing_share.csv")

    model = XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=SEED,
        eval_metric="mlogloss", early_stopping_rounds=50,
    )
    model.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr),
              eval_set=[(X_va, y_va)], verbose=False)
    base = macro_f1(model, X_va, y_va)
    pred = model.predict(X_va)
    print(f"val macro F1 {base:.3f}  balanced acc {balanced_accuracy_score(y_va, pred):.3f}  "
          f"trees {model.best_iteration + 1}")
    per_class = f1_score(y_va, pred, average=None, labels=range(len(classes)))
    print("val F1 per class:", {c: round(f, 3) for c, f in zip(classes, per_class)})

    # gain per single column
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    gain = gain.reindex(features).fillna(0).sort_values(ascending=False)
    (gain / gain.sum()).rename("gain_share").to_csv(OUT_DIR / "gain_per_column.csv")

    # grouped permutation importance on val
    rng = np.random.default_rng(SEED)
    rows = []
    for name, cols in column_groups(features).items():
        drops = []
        for _ in range(N_REPEATS):
            Xp = X_va.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[perm]
            drops.append(base - macro_f1(model, Xp, y_va))
        rows.append({"group": name, "n_columns": len(cols),
                     "f1_drop_mean": np.mean(drops), "f1_drop_std": np.std(drops)})
    perm_df = pd.DataFrame(rows).sort_values("f1_drop_mean", ascending=False)
    perm_df.to_csv(OUT_DIR / "permutation_by_group.csv", index=False)

    # permutation importance of each soil column on its own (own rng, so the numbers above do not change)
    soil_rng = np.random.default_rng(SEED)
    soil_rows = []
    for col in [c for c in features if c.startswith("soil_")]:
        drops = []
        for _ in range(N_REPEATS):
            Xp = X_va.copy()
            Xp[col] = Xp[col].values[soil_rng.permutation(len(Xp))]
            drops.append(base - macro_f1(model, Xp, y_va))
        soil_rows.append({"column": col, "f1_drop_mean": np.mean(drops), "f1_drop_std": np.std(drops)})
    soil_df = pd.DataFrame(soil_rows).sort_values("f1_drop_mean", ascending=False)
    soil_df.to_csv(OUT_DIR / "permutation_soil.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nPermutation importance (macro F1 drop on val when the group is shuffled):")
    print(perm_df.to_string(index=False, float_format="%.4f"))
    print("\nTop 40 single columns by XGBoost gain share:")
    print((gain / gain.sum()).head(40).to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
