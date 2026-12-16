<h1 align="center">US-PolyBench</h1>

<p align="center">
  <a href="https://huggingface.co/datasets/MVRL/US-PolyBench"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset%20(2.3%20GB)-ffd21e?style=flat-square" alt="Hugging Face Dataset"></a>
  <a href="https://github.com/mvrl/Terrifi"><img src="https://img.shields.io/badge/GitHub-TerriFi-24292f?style=flat-square&logo=github" alt="TerriFi"></a>
</p>

<p align="center"><img src="docs/polygons.png" width="90%" alt="US-PolyBench polygons: one example per size band, each built as a connected union of ZIP codes"></p>
<p align="center"><sub>One example per size band from <code>zcta-conus-s0</code>. Blue regions show the constituent ZIP codes; dark outlines show the resulting polygon. County polygons (used for <code>crop_yields</code>) are built the same way.</sub></p>

**US-PolyBench** evaluates Earth location encoders on regional polygon queries across the contiguous United States. Polygons are connected unions of ZIP codes or counties spanning four area bands (100 km² to >100,000 km²). Each task predicts distribution statistics (mean, standard deviation, 10th, and 90th percentiles, ranked nationally) over the relevant part of a polygon:

| Task | Built from | Targets | Measured over |
|---|---|---|---|
| `census` | ZIP codes | income, home value, population density (PDFM) | residents |
| `health` | ZIP codes | 21 CDC PLACES health rates (PDFM) | residents |
| `housing` | ZIP codes | detached, pre-1960, and post-2000 home shares (ACS) | homes |
| `forest` | ZIP codes | live basal area, stand age (USDA FIA) | forest |
| `forest_site` | ZIP codes | site productivity class (USDA FIA) | forest |
| `slope` | ZIP codes | terrain slope (Copernicus GLO-30) | cropland |
| `crop_yields` | Counties | corn, soybean, winter wheat yields (Census of Ag.) | harvested acres |

You supply one feature vector per polygon; US-PolyBench handles all spatial splits, labels, ridge probing, and scoring.

---

## Quickstart

### 1. Install and download data

Requires Python 3.10+. The dataset (2.3 GB) is hosted at [huggingface.co/datasets/MVRL/US-PolyBench](https://huggingface.co/datasets/MVRL/US-PolyBench):

```bash
pip install git+https://github.com/mvrl/US-PolyBench.git
hf download MVRL/US-PolyBench --repo-type dataset --local-dir us-polybench-data
export US_POLYBENCH_DATA=$PWD/us-polybench-data
```

### 2. Compute features for each polygon

US-PolyBench builds polygons by randomly merging neighboring **ZIP codes** (6 tasks) or **counties** (`crop_yields`). Each is generated 3 times with different random seeds (`s0`, `s1`, `s2`) for reliability, giving **6 polygon sets** in total (`zcta-conus-s{0,1,2}` and `county-s{0,1,2}`).

Compute an `(n, d)` `float32` feature array for each set and save it as `my_features/<bank>.npz` (`.parquet` with a `polygon_id` column also works):

```python
import numpy as np
import shapely
from us_polybench import data, points

for bank in ("zcta-conus-s0", "zcta-conus-s1", "zcta-conus-s2",
             "county-s0", "county-s1", "county-s2"):
    ids = data.pool(bank).index.to_numpy(str)                 # string polygon IDs

    # Point-based model (takes uniform interior (lat, lon) points in degrees):
    latlon = points.points(bank, ids, count=512)              # shape: (n, 512, 2)
    X = my_point_model.encode(latlon)                         # -> (n, d) float32

    # Polygon-based model (takes Shapely geometries in (lon, lat)):
    # shapes = data.shapes(data.inventory_of(bank))
    # polygons = [shapely.union_all(shapes[m]) for m in data.members(bank, ids)]
    # X = my_polygon_model.encode(polygons)                   # -> (n, d) float32

    np.savez(f"my_features/{bank}.npz", polygon_id=ids, features=X)
```

*(Tip: use `us_polybench.methods.points.used_polygons(bank)` instead of `data.pool(bank).index` to skip the ~25% of polygons not used in any split. Polygon outline areas in km² are available via `data.outline_areas(bank, ids)`.)*

<details>
<summary>On-disk layout of <code>$US_POLYBENCH_DATA</code></summary>

```text
inventory/{zcta,county}/atoms.parquet    base ZCTAs/counties (ID, center, land/water/outline area)
inventory/{zcta,county}/shapes.parquet   base outlines (WKB, EPSG:4326 lon/lat)
pools/<bank>/*.parquet                   polygons (polygon_id, size_band, area_km2, member_indices)
splits/<bank>/<task>/*.parquet           train/test and inner cross-validation splits (10° and 20°)
labels/<task>/<bank>.parquet             per-polygon targets and eligibility masks
component-sample.npy                     fixed sample points for fitting point-encoder PCA quantiles
```

</details>

### 3. Run the benchmark and report results

```bash
# Quick check: one evaluation (seed 0, 10° spatial split, fold 0)
us-polybench probe census my-model --features my_features/ --seed 0 --scale 10 --fold 0

# Full benchmark: generate all evaluation jobs and run sequentially (or as a cluster job array)
us-polybench plan my-model > jobs.txt
xargs -L1 -I{} sh -c 'us-polybench probe {} --features my_features/' < jobs.txt

# Aggregate results across all tasks
us-polybench report my-model
```

---

## Learnable Pooling (`Pooling` Plugin)

For most models, saving static `.npz` files (Step 2 above) is all you need.

If your pooling **learns from training labels** (for example, TerriFi's adaptive integration learns land-type weights per task), US-PolyBench needs to call it inside each training fold so test labels are never leaked. Subclass `us_polybench.pooling.Pooling` with three methods:

- **`prepare(bank, ids)`** runs **once** per evaluation with the polygon set name (`bank`, e.g. `"zcta-conus-s0"`) and all train + test polygon IDs. Precompute and cache per-polygon inputs here (points or Shapely polygons, just like Step 2) so you don't repeat that work across CV folds.
- **`fit(train_ids, train_labels)`** runs on **training polygons only** (each inner CV fold, then the full training split), given `train_labels` of shape `(len(train_ids), n_stats)`. Learn your pooling parameters and return a fitted copy.
- **`features(ids)`** runs on the fitted copy for any train, validation, or test `ids` and returns `(len(ids), d)` `float32` features in the same order.

```python
# mymodule.py
import numpy as np
import shapely
from us_polybench import data, points
from us_polybench.pooling import Pooling

class MyPooling(Pooling):
    name = "my-model"       # name used in results/ and `us-polybench report`
    learns = True

    def __init__(self, by_id=None, weights=None):
        self.by_id, self.weights = by_id, weights

    def prepare(self, bank, ids):
        # Point-based model:
        latlon = points.points(bank, ids, count=512)        # (n, 512, 2)
        inputs = my_point_model.encode_points(latlon)

        # Polygon-based model (Shapely geometries in lon/lat):
        # shapes = data.shapes(data.inventory_of(bank))
        # polygons = [shapely.union_all(shapes[m]) for m in data.members(bank, ids)]
        # inputs = my_polygon_model.encode_polygons(polygons)

        self.by_id = dict(zip(ids, inputs))

    def fit(self, train_ids, train_labels):
        X = np.stack([self.by_id[i] for i in train_ids])
        weights = learn_pooling_weights(X, train_labels)
        return MyPooling(self.by_id, weights)

    def features(self, ids):
        X = np.stack([self.by_id[i] for i in ids])
        return pool(X, self.weights).astype(np.float32)     # (len(ids), d)
```

Run plugins as `module:Class` (optionally add `--weights FILE` to pass `path=FILE` to `__init__`). See [TerriFi's US-PolyBench plugin](https://github.com/mvrl/Terrifi/tree/main/benchmarks/uspolybench) for a complete polygon-based example:

```bash
us-polybench probe census mymodule:MyPooling --seed 0 --scale 10 --fold 0
us-polybench report my-model
```

---

## Reproduce Paper Baselines

Built-in point-encoder baselines: `satclip`, `tte`, `mind`, `mind-cp` (MIND with Chunked Penalty), `geoclip`, and `climplicit` (512 uniform interior points per polygon; 2,048 for GeoCLIP; pooled by mean, standard deviation, top-16 PCA quantiles, and log area).

1. **Install encoder dependencies** (and clone [MIND](https://github.com/taylor-geospatial/mind/tree/509ad0b5b63d4d6736874f3df505494c3620998a) at commit `509ad0b` to `$MIND_ROOT` for SatCLIP, MIND, GeoCLIP, and Climplicit):
   ```bash
   pip install -e ".[encoders]"
   ```
2. **Embed each of the 6 polygon sets** (once per encoder and set):
   ```bash
   us-polybench embed satclip zcta-conus-s0 --weights /path/to/weights --device cuda
   ```
3. **Probe and report:**
   ```bash
   us-polybench plan satclip > jobs.txt
   xargs -L1 us-polybench probe < jobs.txt
   us-polybench report satclip tte mind --against mind
   ```

---

## Protocol and License

- **Evaluations:** 30 per task (3 random polygon seeds × 2 spatial block splits at 10° and 20° × 5 folds). Features are rescaled to `[0, 1]` and probed with ridge regression (regularization chosen by cross-validation on training splits, balanced across polygon size bands). Test R² is floored at −1 per target, then averaged across targets and evaluations.
- **Controls:** `forest`, `slope`, and `crop_yields` also include unscored full-polygon controls (`us-polybench report ... --controls`) to check whether task-adaptive methods focus on the relevant part of a polygon rather than the entire area.
- **Rebuilding from public sources:** Install `pip install -e ".[build]"` and run `us-polybench build plan` to inspect the build pipeline (`us_polybench/build/`).
- **License:** Code is released under the **MIT License** (`LICENSE`), including the vendored TTE loader (`_vendor/tte`, MIT). Data files retain their upstream dataset licenses (listed in `us_polybench/build/`).
