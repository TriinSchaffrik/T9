from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.metrics import f1_score

from train_models import CLASSES, NOT_FEATURES, TABLE, fit_flat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "feature_importance" / "permutation_soil_per_class.csv"
FIG = ROOT / "figures" / "soil_importance_per_class.png"
N_REPEATS = 10
SEED = 42
SPECIES = ["MA", "KS", "KU", "LV", "HB", "LM", "MUU"]          # by size, as in the notebook
SP_NAME = {"MA": "pine", "KS": "birch", "KU": "spruce", "LV": "grey alder", "HB": "aspen",
           "LM": "black alder", "MUU": "other"}
INK, INK_2 = "#191919", "#666666"


def per_class_f1(model, X, y):
    return f1_score(y, model.predict(X), labels=CLASSES, average=None, zero_division=0)


def compute() -> pd.DataFrame:
    df = pd.read_csv(TABLE, low_memory=False)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    soil = [c for c in features if c.startswith("soil_")]
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]

    model = fit_flat("XGBoost", train[features], train["target"], train["sample_weight"])
    X, y = val[features].copy(), val["target"]
    base = per_class_f1(model, X, y)
    print("val F1 per class:", dict(zip(CLASSES, base.round(3))))

    rng = np.random.default_rng(SEED)
    groups = {"all soil": soil} | {c: [c] for c in soil}
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(N_REPEATS):
            Xp = X.copy()
            Xp[cols] = Xp[cols].values[rng.permutation(len(Xp))]
            drops.append(base - per_class_f1(model, Xp, y))
        drops = np.array(drops)
        for k, c in enumerate(CLASSES):
            rows.append({"variable": name, "species": c, "f1_drop_mean": drops[:, k].mean(),
                         "f1_drop_std": drops[:, k].std(), "n_val": int((y == c).sum())})
        print(f"{name:26s}", " ".join(f"{c} {drops[:, k].mean():+.3f}" for k, c in enumerate(CLASSES)),
              flush=True)
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    return res


def plot(res: pd.DataFrame) -> None:
    m = res.pivot(index="variable", columns="species", values="f1_drop_mean")[SPECIES]
    sd = res.pivot(index="variable", columns="species", values="f1_drop_std")[SPECIES]
    n = res.groupby("species")["n_val"].first()
    # rows: all soil first, then by largest effect in any species; drop columns with no effect anywhere
    single = m.drop(index="all soil")
    single = single[single.abs().max(axis=1) >= 0.002]
    order = ["all soil"] + single.abs().max(axis=1).sort_values(ascending=False).index.tolist()
    m, sd = m.loc[order], sd.loc[order]

    label = lambda v: v.replace("soil_group_", "group: ").replace("soil_", "")
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    lim = np.nanmax(np.abs(m.values))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(m) + 1.6))
    ax.imshow(m.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v, s = m.iat[i, j], sd.iat[i, j]
            if abs(v) < 0.001:
                continue
            weak = abs(v) < 2 * s                 # within noise of the shuffling
            ax.text(j, i, f"{v * 100:+.1f}", ha="center", va="center", fontsize=8.5,
                    color=INK_2 if weak else INK, fontstyle="italic" if weak else "normal")
    ax.axhline(0.5, color="white", linewidth=3)
    ax.set_xticks(range(len(SPECIES)),
                  [f"{SP_NAME[s]}\n{s} (n={n[s]})" for s in SPECIES], fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(m)), [label(v) for v in m.index], color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Which soil variables the model relies on, per species\n"
                 "F1 drop (points) on val when the variable is shuffled; "
                 "blue = soil helps, red = soil hurts; italic grey = within noise (<2 SD)",
                 loc="left", fontsize=10, color=INK)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {FIG}")


if __name__ == "__main__":
    plot(pd.read_csv(OUT) if OUT.exists() and "--plot-only" in __import__("sys").argv else compute())
