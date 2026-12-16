"""Each task's labels per pool polygon, `labels/<set>/<bank>.parquet` (polygon_id, size_band,
label__<target>, eligible__<target>), and each split's draw set (`splits/<bank>/<split>/
eligible.parquet`):

| Set | Bank | Tasks | Builder | Draw set |
|---|---|---|---|---|
| `census`, `pdfm_health` | ZIP codes | census, health | `census` | `census --eligible` |
| `housing` | ZIP codes | housing (ACS homes) | `housing` | `housing --eligible` |
| `forest` | ZIP codes | forest (FIA plots) | `forest` | `lcmap_lcc`'s |
| `forest_site` | ZIP codes | forest site (FIA site class) | `forest --site` | `lcmap_lcc`'s |
| `terrain` | ZIP codes | slope on cropland | `terrain` | `terrain eligible` |
| `census_yields` | counties | corn, soybeans, winter wheat | `yields` | `yields` |
| `lcmap_lcc` | ZIP codes | the forest tasks' draw set | `fractions` | `fractions --bank` |

Shared pieces: `atoms` (the ZCTA source tables), `distribution` (census's template: national
ranks and each polygon's residents' mean, SD, and percentiles), `template` (the pool, and the
template summed over atoms for units that are not atoms), `atomraster` (the ZCTA atom raster that
rasters and plots are placed by).
"""
