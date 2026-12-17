# 6-class XGBoost (no MUU in training); parcels with max probability below a threshold -> MUU.
# Threshold from 5-fold spatial-block CV on train+val, then val (fit on train) and test (fit on
# train+val) are compared with the 7-class flat XGBoost (predictions from soil_ablation.py).
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from train_models import CLASSES, NOT_FEATURES, OUT_DIR, TABLE, Stage

ROOT = Path(__file__).resolve().parents[1]
BASELINE = OUT_DIR / "soil_ablation_predictions.csv"
FIG = ROOT / "figures" / "xgb_reject_muu_threshold.png"
THRESHOLDS = np.round(np.arange(0.20, 0.951, 0.01), 2)
N_FOLDS = 5
N_BOOT = 2000
SEED = 42
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def fit6(X, y):
    keep = y != "MUU"
    m = Stage("XGBoost")
    return m.fit(X[keep], y[keep], compute_sample_weight("balanced", y[keep]))


def proba(m, X):
    return m.model.predict_proba(X.values), m.le.classes_


def reject(p, classes, t):
    return np.where(p.max(1) < t, "MUU", classes[p.argmax(1)])


def scores(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
            "kappa": cohen_kappa_score(y, pred),
            "muu_f1": f1_score(y, pred, labels=["MUU"], average="macro", zero_division=0)}


def block_ci(df, a, b, metric):
    rng = np.random.default_rng(SEED)
    blocks = df["spatial_block"].unique()
    by = {k: g for k, g in df.groupby("spatial_block")}
    diffs = []
    for _ in range(N_BOOT):
        s = pd.concat([by[k] for k in rng.choice(blocks, len(blocks))])
        diffs.append(scores(s["true"], s[a])[metric] - scores(s["true"], s[b])[metric])
    return np.percentile(diffs, [2.5, 97.5])


def main() -> None:
    df = pd.read_csv(TABLE)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    orig = df.drop_duplicates("id")                      # no MUU oversampling copies
    train, val, test = (orig[orig.split == s] for s in ["train", "val", "test"])
    trainval = pd.concat([train, val])

    # 1. threshold from out-of-fold probabilities on train+val
    oof = []
    for k, (a, b) in enumerate(GroupKFold(N_FOLDS).split(trainval, groups=trainval.spatial_block)):
        t0 = time.time()
        fr, ho = trainval.iloc[a], trainval.iloc[b]
        p, cl = proba(fit6(fr[features], fr["target"]), ho[features])
        oof.append((ho["target"].values, p, cl))
        print(f"fold {k + 1}/{N_FOLDS} ({time.time() - t0:.0f} s)", flush=True)
    y_oof = np.concatenate([o[0] for o in oof])
    p_oof = np.concatenate([o[1] for o in oof])
    cl = oof[0][2]
    sweep = pd.DataFrame([{"threshold": t, **scores(y_oof, reject(p_oof, cl, t)),
                           "share_to_muu": (p_oof.max(1) < t).mean()} for t in THRESHOLDS])
    best = sweep.loc[sweep.macro_f1.idxmax(), "threshold"]
    sweep.to_csv(OUT_DIR / "xgb_reject_muu_cv_sweep.csv", index=False)
    print(f"CV threshold {best}  (OOF macro F1 {sweep.macro_f1.max():.4f}, "
          f"MUU in train+val: {(y_oof == 'MUU').sum()})")

    # 2. val and test vs 7-class XGBoost
    base = pd.read_csv(BASELINE)
    base = base[(base.model == "XGBoost") & (base.feature_set == "all features")]
    rows, preds = [], []
    for phase, fit_rows, ev in [("val", train, val), ("test", trainval, test)]:
        p, c = proba(fit6(fit_rows[features], fit_rows["target"]), ev[features])
        d = pd.DataFrame({"id": ev["id"].values, "spatial_block": ev["spatial_block"].values,
                          "true": ev["target"].values, "reject": reject(p, c, best),
                          "max_proba": p.max(1)})
        d = d.merge(base[base.phase == phase][["id", "pred"]].rename(columns={"pred": "flat7"}), on="id")
        d["phase"] = phase
        preds.append(d)
        s7, sr = scores(d["true"], d["flat7"]), scores(d["true"], d["reject"])
        for m in s7:
            lo, hi = block_ci(d, "reject", "flat7", m)
            rows.append({"phase": phase, "metric": m, "flat7": s7[m], "reject": sr[m],
                         "gain": sr[m] - s7[m], "ci_low": lo, "ci_high": hi})
        f1s = lambda col: f1_score(d["true"], d[col], labels=CLASSES, average=None, zero_division=0)
        print(f"\n{phase}: per-class F1  flat7 / reject")
        for c_, a_, b_ in zip(CLASSES, f1s("flat7"), f1s("reject")):
            print(f"  {c_:4s} {a_:.3f} / {b_:.3f}  ({b_ - a_:+.3f})")
        mu = d[d.true == "MUU"]
        print(f"  MUU correct flat7 {(mu.flat7 == 'MUU').sum()}/{len(mu)}, reject {(mu.reject == 'MUU').sum()}/{len(mu)}; "
              f"predicted MUU flat7 {(d.flat7 == 'MUU').sum()}, reject {(d.reject == 'MUU').sum()}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "xgb_reject_muu_results.csv", index=False)
    pd.concat(preds).to_csv(OUT_DIR / "xgb_reject_muu_predictions.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    plot(sweep, best)


def plot(sweep, best):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for col, name, color in [("macro_f1", "macro F1 (7 classes)", "#257de0"),
                             ("muu_f1", "MUU F1", "#f47230")]:
        ax.plot(sweep.threshold, sweep[col], color=color, linewidth=2)
        ax.annotate(name, (sweep.threshold.iloc[-1], sweep[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axvline(best, color="#8a8a8a", linewidth=1, linestyle="--")
    ax.annotate(f"chosen {best:.2f}", (best, 0.4), xytext=(4, 0),
                textcoords="offset points", color=INK_2, fontsize=9)
    ax.set_xlabel("probability threshold (below -> MUU)", color=INK_2)
    ax.set_title("6-class XGBoost + MUU threshold, out-of-fold on train+val (5 spatial folds)",
                 loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK_2, length=0)
    fig.savefig(FIG, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {FIG}")


if __name__ == "__main__":
    main()
