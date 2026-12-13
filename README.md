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

## Soil groups

The soil map (Maa- ja Ruumiamet, `Mullakaart.gdb`) has 100+ soil codes (`Siffer`).
`data/soil_siffer_groups.csv` maps each code to one of 15 groups, with moisture
(1 dry - 5 peat) and base status (1 acidic, poor - 4 calcareous, rich).

| id | group | moisture | base | soils |
|---|---|---|---|---|
| 0 | NODATA_WATER | - | - | water, settlements, unmapped |
| 1 | CALC_DRY | 1 | 4 | thin soils on limestone, rendzinas |
| 2 | RICH_DRY | 1 | 3 | leached soils |
| 3 | PODZ_LOAM | 1 | 2 | podzolised loamy soils |
| 4 | SAND_PODZOL | 1 | 1 | sandy podzols |
| 5 | RICH_GLEYED | 2 | 3-4 | gleyed calcareous and leached soils |
| 6 | PODZ_GLEYED | 2 | 1-2 | gleyed podzols, pseudopodzols |
| 7 | RICH_GLEY | 3 | 3-4 | rich gley soils |
| 8 | PODZ_GLEY | 3 | 1-2 | podzolic gley soils |
| 9 | PEATY | 4 | 1-4 | peaty soils (thin peat layer) |
| 10 | FEN_PEAT | 5 | 3 | fen peat (groundwater-fed) |
| 11 | BOG_PEAT | 5 | 1-2 | bog and transitional peat (rain-fed) |
| 12 | ALLUVIAL | 2-5 | 3 | floodplain soils |
| 13 | COASTAL | 1-5 | 3 | coastal soils |
| 14 | ANTHROPOGENIC | varies | - | quarries, mines, fill |

Per parcel (`combine/build_combined_table.py`): `soil_group` = group with the largest area
(one-hot), `soil_group_share` = its share of the parcel, `soil_moisture` and `soil_base` =
area-weighted means over all soil polygons in the parcel.

## Preparation (`preprocess/preprocess.py`)

- **Removed parcels:** no Forest Register match, summer NDVI < 0.5 (likely felled or damaged).
- **Dropped columns:** location (`x`, `y`, `subregion`), Sentinel-2 `_mean` and the winter windows (did not improve val results).
- **Split:** whole 5 km blocks go to train / val / test (70 / 15 / 15), class shares equal.
- **Empty values** (mostly cloudy windows) are filled with the train median.
- **Class balance:** MUU oversampled to 500 rows in train (as TreeSpecies, so MUU ids repeat);
  `sample_weight` = balanced class weights.

## Feature importance (`preprocess/feature_importance.py`, `preprocess/compare_feature_sets.py`)

Used to choose the Sentinel-2 columns. Results: `output/feature_importance/`.

`feature_importance.py` trains one XGBoost model and shuffles groups of columns on val
(macro F1 drop, 5 repeats). The saved results come from the full table **before** column
selection (median and mean, all 32 windows incl. winter); run on the current table it only
sees the kept columns.

| group | macro F1 drop | note |
|---|---|---|
| S2 median (all) | 0.489 | the model relies mostly on medians |
| S2 mean (all) | 0.116 | largely repeats the median -> dropped |
| window 2025-03-22 | 0.062 | best single date: early spring, deciduous trees leafless |
| windows 06-10, 09-28 | 0.027, 0.023 | summer and autumn colouring |
| EVI, NBR | 0.040, 0.038 | best variables, then NDRE and B6 |
| CHM, soil | 0.028, 0.024 | both useful; `soil_group_FEN_PEAT` has the highest single-column gain, see "Soil" |
| winter windows (01-01, 02-10, 10-28, 11-27) | ~0 | mostly empty (up to 99.8% missing, `missing_share.csv`) |

Shuffling a group of correlated columns understates its importance (the model can use the
others), so small groups look less important than they are; the ranking is what matters.

`compare_feature_sets.py` retrains XGBoost (3 seeds) with different Sentinel-2 sets and
compares val macro F1 (`feature_set_comparison.csv`). It reads the version 1 table, so run
`preprocess.py --keep-input` (or `combine/build_combined_table.py` again) first.

## Training (`train/train_models.py`)

RandomForest, XGBoost, LightGBM and CatBoost each:
- **flat:** one 7-class model;
- **hierarchical:** TreeSpecies' 4 stages (conifer / deciduous / MUU -> KU vs MA -> LV vs
  rest -> HB vs KS vs LM) with its oversampling and 18 extra features.

Models are compared on val (trained on train)
Results: `output/models/`.

## Soil (`train/soil_ablation.py`, `plot_soil_ablation.py`, `soil_importance_per_class.py`)

**Ablation:** flat XGBoost and LightGBM retrained with and without the 18 soil columns
(val: trained on train, test: trained on train+val). 95% CI from a 5 km block bootstrap.
Gain from soil in points, **bold** = significant:

| | XGB val | LGBM val | XGB test | LGBM test |
|---|---|---|---|---|
| accuracy | **+0.96** | **+0.77** | **+0.54** | +0.19 |
| macro F1 | **+1.94** | **+1.61** | -1.44 | -4.40 |
| kappa | **+1.39** | **+1.14** | **+0.79** | +0.29 |

Soil gives a consistent, significant gain on val and on test accuracy/kappa for XGBoost.
The test macro F1 drop is not significant and comes from MUU (8 parcels, 1-2 parcels differ).
Removing CHM costs 1.5 accuracy points on test.

**Per species:** F1 drop on val when soil is shuffled (XGBoost; this shows how much the model
relies on soil, not the retrained gain above). \* = within noise.

| | pine | birch | spruce | grey alder | aspen | black alder |
|---|---|---|---|---|---|---|
| all soil | +0.8 | +4.2 | +1.9 | +7.8 | +8.9 | +7.0 |
| soil_moisture | +0.6 | +2.7 | +0.2* | +6.1 | +7.1 | +7.3 |

Soil is key for the alders and aspen, which grow on wetter, richer sites. Most of it comes
through `soil_moisture`, which already holds the soil-group information (peat = 5), so single
group columns like `FEN_PEAT` change little when shuffled alone.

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
python train/soil_ablation.py                             # ~30 min, restartable
python train/plot_soil_ablation.py
python train/soil_importance_per_class.py                 # ~5 min; --plot-only to redraw
# metrics: open 6_Performance_metrics.ipynb from the T9 folder
```

## Data sources

| data | source | licence |
|---|---|---|
| parcels, labels | Liis Lille, TreeSpecies project | not redistributable |
| Sentinel-2 L2A | Copernicus Data Space Ecosystem | Copernicus open licence |
| Forest Register (filtering only) | Keskkonnaagentuur | public data |
| soil map, canopy height | Maa- ja Ruumiamet | open data, credit "Maa- ja Ruumiamet <year>" |
