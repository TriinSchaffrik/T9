# T9: Tree species classification (Subregions 1-3)

Predicts the main tree species of forest parcels from Sentinel-2, soil and canopy height.

## The table

`output/combined/subregions1-3_parcels_s2_soil_chm_v2.csv`: 28,496 parcels, 466 columns.

| columns | what |
|---|---|
| `id`, `split`, `spatial_block`, `sample_weight` | key, train/val/test, 5 km block, class weight (not features) |
| `target` | MA pine 13,608, KS birch 7,695, KU spruce 3,272, LV grey alder 2,216, HB aspen 941, LM black alder 710, MUU other 54 |
| `parcel_area_m2` | parcel area |
| `soil_*` (18) | soil group (15 one-hot columns), group share, moisture, base status |
| `chm_*` (10) | canopy height statistics and scan source |
| `<variable>_median_<window>` (432) | Sentinel-2 2025, cloud-free pixels, median over the parcel |

Sentinel-2: bands B2-B12 (10) and indices NDVI, NDRE, NDMI, NBR, EVI, CIRE in 27 ten-day
windows from 2025-01-31 to 2025-10-18 (date = window start).

## Preparation (`preprocess/preprocess.py`)

- **Removed parcels:** no Forest Register match, summer NDVI < 0.5 (likely felled or damaged).
- **Dropped columns:** location (`x`, `y`, `subregion`), Sentinel-2 `_mean` and the winter windows (did not improve val results).
- **Split:** whole 5 km blocks go to train / val / test (70 / 15 / 15), class shares equal.
- **Empty values** (mostly cloudy windows) are filled with the train median.
- **Class balance:** MUU oversampled to 500 rows in train (as TreeSpecies, so MUU ids repeat);
  `sample_weight` = balanced class weights.

## Training (`train/train_models.py`)

RandomForest, XGBoost, LightGBM and CatBoost each:
- **flat:** one 7-class model;
- **hierarchical:** TreeSpecies' 4 stages (conifer / deciduous / MUU -> KU vs MA -> LV vs
  rest -> HB vs KS vs LM) with its oversampling and 18 extra features.

Models are compared on val (trained on train)
Results: `output/models/`.

## Metrics (`6_Performance_metrics.ipynb`)

Reads `output/models/confusion_matrices.csv` and calculates, for any model: per-class precision, recall, specificity, F1/Dice; macro, weighted and micro averages; accuracy, balanced accuracy, kappa, MCC. Then compares all models: a table, F1 plots, F1 per species and all confusion matrices.

## Important decisions

| decision | why |
|---|---|
| `target` = Forest Register main species (TreeSpecies `rename_classes.py`), all except MA, KS, KU, LV, HB, LM grouped as MUU | ready-made labels from TreeSpecies (`data/final_split_clean.gpkg`) |
| Median per parcel, not mean | less affected by edge pixels and clouds; mean did not help |
| No winter windows | snow and clouds |
| Remove parcels with < 50% register overlap | parcel does not match the stand |
| Remove parcels with summer NDVI < 0.5 | probably felled or damaged |
| No location columns (`x`, `y`, `subregion`) | model should learn the trees, not the place |
| Own split by 5 km blocks (70/15/15) | nearby parcels are similar |
| Fill empty values with the train median | uses no val/test information |
| MUU oversampled to 500 + balanced weights | MUU is tiny (54 parcels), small classes count more |
| Same settings as TreeSpecies, no tuning | fair comparison with TreeSpecies results |
| Flat and hierarchical models | check if the TreeSpecies 4-stage setup helps |
| Macro F1 as main score | every species counts the same |

## How to run

Needs `data/final_split_clean.gpkg` (parcels and labels from TreeSpecies, not included) and
a Copernicus Data Space account: copy `.env.example` to `.env` and fill in your client id
and secret.

```
pip install -r requirements.txt
python sentinel2/download_sentinel2_10day_statistical.py   # hours; needs .env
python forest_registry/download_forest_registry.py
python height/download_chm.py
python height/soil_height_data.py --download-only          # soil map
python combine/build_combined_table.py                    # ~15 min
python preprocess/preprocess.py                           # the table above
python train/train_models.py                              # ~1 h
# metrics: open 6_Performance_metrics.ipynb from the T9 folder
```

## Data sources

| data | source | licence |
|---|---|---|
| parcels, labels | Liis Lille, TreeSpecies project | not redistributable |
| Sentinel-2 L2A | Copernicus Data Space Ecosystem | Copernicus open licence |
| Forest Register (filtering only) | Keskkonnaagentuur | public data |
| soil map, canopy height | Maa- ja Ruumiamet | open data, credit "Maa- ja Ruumiamet <year>" |
