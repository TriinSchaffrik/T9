from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "output" / "models" / "soil_ablation_predictions.csv"
SUMMARY = ROOT / "output" / "models" / "soil_ablation_summary.csv"
FIG = ROOT / "figures"

N_BOOT = 2000
SEED = 42
CLASSES = ["HB", "KS", "KU", "LM", "LV", "MA", "MUU"]
SPECIES = ["MA", "KS", "KU", "LV", "HB", "LM", "MUU"]          # by size, as in the notebook
SP_NAME = {"MA": "pine", "KS": "birch", "KU": "spruce", "LV": "grey alder", "HB": "aspen",
           "LM": "black alder", "MUU": "other"}
METRICS = {"macro_f1": "Macro F1", "accuracy": "Accuracy", "kappa": "Cohen's kappa"}

INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
WITH, WITHOUT = "#257de0", "#a3a3a3"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlecolor": INK,
                     "axes.labelcolor": INK_2, "text.color": INK})


def tidy(ax, grid="x"):
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, length=0)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved figures/{name}.png")


# metrics from confusion matrices (rows true, columns predicted); work on stacks (..., 7, 7)
def metrics(cm):
    n = cm.sum((-2, -1))
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows, cols = cm.sum(-1), cm.sum(-2)
    denom = rows + cols
    f1 = np.divide(2 * tp, denom, out=np.zeros(tp.shape), where=denom > 0)
    po = tp.sum(-1) / n
    pe = (rows * cols).sum(-1) / n ** 2
    return {"accuracy": po, "macro_f1": f1.mean(-1), "kappa": (po - pe) / (1 - pe),
            **{f"f1_{c}": f1[..., i] for i, c in enumerate(CLASSES)}}


def block_cms(d):
    """Confusion matrix per spatial block: array (n_blocks, 7, 7)."""
    t = d["true"].map(CLASSES.index).values
    p = d["pred"].map(CLASSES.index).values
    b = d["block_idx"].values
    cm = np.zeros((d["block_idx"].max() + 1, 7, 7))
    np.add.at(cm, (b, t, p), 1)
    return cm


def main() -> None:
    df = pd.read_csv(PRED)
    rng = np.random.default_rng(SEED)

    rows = []
    cms = {}       # (phase, model, set) -> total confusion matrix
    for phase, dp in df.groupby("phase", sort=False):
        blocks = {b: i for i, b in enumerate(sorted(dp["spatial_block"].unique()))}
        dp = dp.assign(block_idx=dp["spatial_block"].map(blocks))
        # same block resamples for every model and set -> paired differences
        counts = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=N_BOOT)
        for model, dm in dp.groupby("model", sort=False):
            per_set = {s: block_cms(g) for s, g in dm.groupby("feature_set")}
            point = {s: metrics(c.sum(0)) for s, c in per_set.items()}
            boot = {s: metrics(np.tensordot(counts, c, axes=1)) for s, c in per_set.items()}
            for s, c in per_set.items():
                cms[(phase, model, s)] = c.sum(0)
            for ref, label in [("without soil", "soil"), ("without CHM", "CHM")]:
                for m in point["all features"]:
                    diff = boot["all features"][m] - boot[ref][m]
                    rows.append({
                        "phase": phase, "model": model, "added": label, "metric": m,
                        "with": point["all features"][m], "without": point[ref][m],
                        "gain": point["all features"][m] - point[ref][m],
                        "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
                        "p_gain_le_0": (diff <= 0).mean(),
                    })
    res = pd.DataFrame(rows)
    res.to_csv(SUMMARY, index=False)
    pd.set_option("display.width", 200)
    print(res[res.metric.isin(METRICS)].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    combos = [(m, p) for m in ["XGBoost", "LightGBM"] for p in ["val", "test"]]
    combo_label = [f"{m}, {p}" for m, p in combos]

    # 1. scores with and without soil
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    soil = res[res.added == "soil"].set_index(["model", "phase", "metric"])
    y = np.arange(len(combos))[::-1]
    for ax, (m, title) in zip(axes, METRICS.items()):
        r = soil.xs(m, level="metric").loc[combos]
        ax.hlines(y, r["without"], r["with"], color=GRID, linewidth=3, zorder=1)
        ax.scatter(r["without"], y, s=60, color=WITHOUT, zorder=2, label="without soil",
                   edgecolor="white", linewidth=1.5)
        ax.scatter(r["with"], y, s=60, color=WITH, zorder=3, label="with soil",
                   edgecolor="white", linewidth=1.5)
        for yi, (lo, hi, g) in zip(y, r[["without", "with", "gain"]].values):
            ax.annotate(f"{g:+.3f}", (max(lo, hi), yi), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK_2)
        lo, hi = r[["without", "with"]].values.min(), r[["without", "with"]].values.max()
        pad = (hi - lo) * 0.35
        ax.set_xlim(lo - pad, hi + pad * 2)
        ax.set_title(title, loc="left")
        tidy(ax)
    axes[0].set_yticks(y, combo_label)
    axes[0].set_ylim(-0.6, len(combos) - 0.4)
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2,
                   labelcolor=INK_2, handletextpad=0.2)
    fig.suptitle("Scores with and without the 18 soil columns", x=0.02, ha="left", y=1.12, fontsize=13)
    save(fig, "soil_scores_with_without")

    # 2. confusion matrix change, XGBoost test
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, phase in zip(axes, ["val", "test"]):
        order = [CLASSES.index(s) for s in SPECIES]
        d = (cms[(phase, "XGBoost", "all features")] - cms[(phase, "XGBoost", "without soil")])
        d = d[np.ix_(order, order)]
        lim = max(np.abs(d).max(), 1)
        # good = blue: more on the diagonal, fewer off it
        good = np.where(np.eye(7, dtype=bool), d, -d)
        ax.imshow(good, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim))
        for i in range(7):
            for j in range(7):
                if d[i, j]:
                    ax.text(j, i, f"{d[i, j]:+.0f}", ha="center", va="center", fontsize=9,
                            color="white" if abs(d[i, j]) > 0.6 * lim else INK)
        ax.set_xticks(range(7), SPECIES)
        ax.set_yticks(range(7), SPECIES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.tick_params(colors=INK_2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        n_fixed = int(np.trace(d))
        ax.set_title(f"XGBoost, {phase}: {n_fixed:+d} correct parcels", loc="left")
    fig.suptitle("Change in parcel counts when soil is added  (blue = better: more correct, fewer errors)",
                 x=0.02, ha="left", y=1.0, fontsize=13)
    save(fig, "soil_confusion_change")


if __name__ == "__main__":
    main()
