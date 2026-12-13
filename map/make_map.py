"""10x10 km tree species map for T9.

Stand-level predictions rasterised to a 10 m GeoTIFF (EPSG:3301), as in Liis Lille's task:
band 1 = class code 1-7, band 2 = confidence 0-1, NoData outside forest stands.
The model is trained on train+val WITHOUT any stand inside the map area, so every
stand on the map is unseen.

Area: 10 x 10 km in Subregion 2, western Estonia (L-EST97 490000-500000 E,
6540000-6550000 N, centre about 59.04 N 23.91 E), chosen for many test stands and a mix of species.
Outputs in output/map/: GeoTIFF, PNG preview, map_check.json (majority pixel class per
stand vs the Forest Register) and map_check_stands.csv.

usage: python map/make_map.py   (after preprocess/preprocess.py)
"""
import sys, json
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

repo = Path(__file__).resolve().parents[1]
out = repo / "output" / "map"
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(repo / "train"))
import train_models as tm

CODES = {"MA": 1, "KS": 2, "KU": 3, "LV": 4, "LM": 5, "HB": 6, "MUU": 7}
X0, Y0, SIZE, RES = 490000, 6540000, 10000, 10   # 5 km blocks gx 98-99, gy 1308-1309

df = pd.read_csv(tm.TABLE)
feats = [c for c in df.columns if c not in tm.NOT_FEATURES]
xy = df["spatial_block"].str.split("_", expand=True).astype(int)
in_area = xy[0].between(X0 // 5000, X0 // 5000 + 1) & xy[1].between(Y0 // 5000, Y0 // 5000 + 1)

# train on train+val outside the area
tr = df[df["split"].isin(["train", "val"]) & ~in_area]
model = tm.fit_flat("XGBoost", tr[feats], tr["target"], compute_sample_weight("balanced", tr["target"]))

area = df[in_area].drop_duplicates("id").copy()
proba = model.model.predict_proba(area[feats].values)
pred = tm.predict_flat(model, area[feats])
area["pred"] = np.asarray(pred)
if proba is not None:
    area["conf"] = proba.max(axis=1)

# stand polygons
g = gpd.read_file(repo / "data" / "final_split_clean.gpkg")
g["id"] = g["id_left"].astype("int64")
g = g.merge(area[["id", "target", "split"] + ["pred"] + (["conf"] if "conf" in area else [])],
            on="id", how="inner", suffixes=("_reg", ""))
g = g.to_crs(3301)

W = H = SIZE // RES
transform = from_origin(X0, Y0 + SIZE, RES, RES)
cls = rasterize(((geom, CODES[p]) for geom, p in zip(g.geometry, g["pred"])),
                out_shape=(H, W), transform=transform, fill=0, dtype="uint8")
conf = rasterize(((geom, float(c)) for geom, c in zip(g.geometry, g.get("conf", pd.Series(1.0, index=g.index)))),
                 out_shape=(H, W), transform=transform, fill=-1, dtype="float32")
conf[cls == 0] = -1

tif = out / "T9_species_map_10km.tif"
with rasterio.open(tif, "w", driver="GTiff", height=H, width=W, count=2, dtype="float32",
                   crs="EPSG:3301", transform=transform, nodata=-1, compress="deflate") as dst:
    dst.write(np.where(cls == 0, -1, cls.astype("float32")).astype("float32"), 1)
    dst.write(conf, 2)
    dst.set_band_description(1, "class 1 MA 2 KS 3 KU 4 LV 5 LM 6 HB 7 MUU")
    dst.set_band_description(2, "confidence 0-1")

# pixel check: majority class of the pixels inside each stand vs the Forest Register
labels = rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)),
                   out_shape=(H, W), transform=transform, fill=0, dtype="int32")
maj = {}
for i in range(len(g)):
    px = cls[labels == i + 1]
    px = px[px > 0]
    if len(px):
        maj[i] = np.bincount(px).argmax()
inv = {v: k for k, v in CODES.items()}
chk = g.iloc[list(maj)].copy()
chk["map_class"] = [inv[maj[i]] for i in maj]
y_true = chk["target"]
res = {
    "stands_on_map": int(len(g)),
    "stands_checked": int(len(chk)),
    "test_stands_on_map": int((g["split"] == "test").sum()),
    "accuracy": round(accuracy_score(y_true, chk["map_class"]), 3),
    "macro_f1_6": round(f1_score(y_true, chk["map_class"], labels=["MA", "KS", "KU", "LV", "LM", "HB"], average="macro", zero_division=0), 3),
    "f1_main": {k: round(v, 3) for k, v in zip(["MA", "KS", "KU"], f1_score(y_true, chk["map_class"], labels=["MA", "KS", "KU"], average=None, zero_division=0))},
    "forest_pixels": int((cls > 0).sum()),
    "class_pixels": {inv[c]: int((cls == c).sum()) for c in range(1, 8)},
}
labs = list(CODES)
res["confusion"] = pd.DataFrame(confusion_matrix(y_true, chk["map_class"], labels=labs), index=labs, columns=labs).to_dict()
json.dump(res, open(out / "map_check.json", "w"), indent=1)
chk[["id", "target", "map_class", "split"]].to_csv(out / "map_check_stands.csv", index=False)
print(json.dumps({k: v for k, v in res.items() if k != "confusion"}, indent=1))

# PNG preview
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
names = ["MA pine", "KS birch", "KU spruce", "LV grey alder", "LM black alder", "HB aspen", "MUU other"]
cols = ["#2f6b3a", "#e0c341", "#1f4e79", "#c7703a", "#7a3e8f", "#d94f70", "#8c8c8c"]
fig, ax = plt.subplots(1, 2, figsize=(13, 6.4), dpi=150)
ax[0].imshow(cls, cmap=ListedColormap(["#f4f1ea"] + cols), vmin=0, vmax=7, interpolation="nearest")
ax[0].set_title("Dominant species, 10 x 10 km test area")
ax[0].legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc="lower left", fontsize=8)
im = ax[1].imshow(np.ma.masked_less(conf, 0), cmap="viridis", vmin=0.3, vmax=1, interpolation="nearest")
ax[1].set_title("Model confidence")
fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02)
for a in ax:
    a.set_xticks([0, 500, 1000]); a.set_xticklabels(["490 km", "495", "500"])
    a.set_yticks([0, 500, 1000]); a.set_yticklabels(["6550 km", "6545", "6540"])
    a.set_facecolor("#f4f1ea")
plt.tight_layout()
plt.savefig(out / "T9_species_map_10km.png")
