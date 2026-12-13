import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from train_models import CLASSES, NOT_FEATURES, OUT_DIR, TABLE, fit_flat

OUT = OUT_DIR / "soil_ablation_predictions.csv"
PARTS = OUT_DIR / "soil_ablation_parts"
MODELS = ["XGBoost", "LightGBM"]


def main() -> None:
    df = pd.read_csv(TABLE)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    soil = [c for c in features if c.startswith("soil_")]
    chm = [c for c in features if c.startswith("chm_")]
    feature_sets = {
        "all features": features,
        "without soil": [c for c in features if c not in soil],
        "without CHM": [c for c in features if c not in chm],
    }
    print(f"{len(features)} features, {len(soil)} soil, {len(chm)} CHM")

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    trainval = pd.concat([train, val])
    phases = {
        "val": (train, train["sample_weight"], val),
        "test": (trainval, compute_sample_weight("balanced", trainval["target"]), test),
    }

    PARTS.mkdir(exist_ok=True)
    parts = []
    for phase, (fit_rows, w, eval_rows) in phases.items():
        for model_name in MODELS:
            for set_name, cols in feature_sets.items():
                part = PARTS / f"{phase}_{model_name}_{set_name.replace(' ', '_')}.csv"
                parts.append(part)
                if part.exists():
                    print(f"{phase:4s} {model_name:9s} {set_name:13s} already done, skipping", flush=True)
                    continue
                t0 = time.time()
                model = fit_flat(model_name, fit_rows[cols], fit_rows["target"], w)
                pred = model.predict(eval_rows[cols])
                y = eval_rows["target"]
                print(f"{phase:4s} {model_name:9s} {set_name:13s} acc {accuracy_score(y, pred):.4f}  "
                      f"macro F1 {f1_score(y, pred, average='macro', labels=CLASSES, zero_division=0):.4f}"
                      f"  ({time.time() - t0:.0f} s)", flush=True)
                tmp = part.with_suffix(".tmp")
                pd.DataFrame({
                    "id": eval_rows["id"].values, "spatial_block": eval_rows["spatial_block"].values,
                    "phase": phase, "model": model_name, "feature_set": set_name,
                    "true": y.values, "pred": pred,
                }).to_csv(tmp, index=False)
                tmp.replace(part)  # only a complete file counts as done
    pd.concat(pd.read_csv(p) for p in parts).to_csv(OUT, index=False)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
