"""Rebuilding the released data from public sources: the inventories, pools, labels, and splits
under `us_polybench.data.root()`, each step a module run as

    python -m us_polybench.build [--raw DIR] [--work DIR] STEP ARGS...   # or: us-polybench build
    python -m us_polybench.build plan       # every step's command, in order

Raw sources are read from `--raw` (`$US_POLYBENCH_RAW`, by default `<data root>/raw`), at the paths
below; intermediate files (the atom raster, slope tiles, per-atom areas) go to `--work`
(`$US_POLYBENCH_WORK`, by default `<data root>/work`). Every random draw comes from a named,
seeded stream, so a rebuild from the same sources gives the released files.

The steps, in order (`plan` prints them for every bank):

1. **Inventories** (`inventory`): the ZIP-code and county atoms, outlines, and shared borders.
2. **Pools** (`pools`, on `growth`, `shape`, `adjacency`): per split seed, connected unions of
   atoms grown in four size bands (`pools.POOL_PLAN`).
3. **Atom raster** (`labels.atomraster`): which ZCTA each pixel of a 5" grid is in, by tiles.
4. **Labels and draw sets** (`labels`): each label set per bank, and each split's eligible
   polygons; the raster tasks (LCMAP shares, slope) first sum areas per ZCTA by tiles or windows.
5. **Splits** (`splits`, on `folds`): per split, the folds and every evaluation's train, test,
   and inner polygons.

Raw sources, each: its path under raw/; what it is; where it is published; its version; its
licence where the source's own record states one ("-" where none was recorded: the US federal
products are generally in the public domain and the elevation model has the Copernicus DEM
licence, but check each provider's terms).

- `tiger/tl_2023_us_zcta520.zip`: Census Bureau TIGER/Line ZIP Code Tabulation Areas;
  www2.census.gov/geo/tiger/TIGER2023/ZCTA520/; 2023; -.
- `tiger/tl_2020_us_county.zip`: Census Bureau TIGER/Line counties;
  www2.census.gov/geo/tiger/TIGER2020/COUNTY/; 2020; -.
- `coordbench/pdfm_conus27/data.parquet`: PDFM CONUS27's ZIP records (Google's population dynamics
  benchmark, github.com/google-research/population-dynamics, data/benchmarks/conus27.csv) as
  CoordBench pins them; huggingface.co/datasets/taylor-geospatial/coordbench, config
  `pdfm_conus27`; CoordBench's pinned table; Apache-2.0 for the repository, the data file not
  explicitly cleared (CoordBench's README).
- `acs/acsdt5y2022-b25024.dat`, `acs/acsdt5y2022-b25034.dat`: American Community Survey tables
  B25024 and B25034, table-based summary files;
  www2.census.gov/programs-surveys/acs/summary_file/2022/table-based-SF/data/5YRData/;
  2018-2022 5-year estimates; -.
- `fia/ENTIRE_PLOT.csv`, `fia/ENTIRE_COND.csv`: USDA Forest Inventory and Analysis, all states'
  plot and condition tables; the FIA DataMart, apps.fs.usda.gov/fia/datamart/ (CSV); downloaded
  2026-10-31; -.
- `nass/qs.crops_20261031.txt.gz`: USDA NASS Quick Stats, the bulk crops file;
  www.nass.usda.gov/datasets/; 2026-10-31; -.
- `cdl/2021_30m_cdls.tif`: USDA NASS Cropland Data Layer, unzipped from 2021_30m_cdls.zip;
  www.nass.usda.gov/Research_and_Science/Cropland/Release/; 2021; -.
- `copdem30/<tile>.tif`: Copernicus GLO-30 DEM, the 1,181 tiles named in `copdem30_tiles.txt`;
  copernicus-dem-30m.s3.amazonaws.com/<tile>/<tile>.tif; GLO-30; -.
- `lcmap/LCMAP_CU_2020_V13_LCPRI.tif`, `lcmap/LCMAP_CU_2021_V13_LCPRI.tif`: USGS LCMAP CONUS
  primary land cover; edcintl.cr.usgs.gov/downloads/sciweb1/shared/lcmap/public/
  full_extent_downloads/version_13/primary-landcover_conus_year_data/; v1.3, 2020 and 2021; -.
"""
