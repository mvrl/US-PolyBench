"""US-PolyBench: regional polygon benchmark for Earth location encoders.

Polygons are connected unions of contiguous U.S. ZIP codes (ZCTAs) or counties across four area
bands (100 km² to >100,000 km²). Each task evaluates distribution statistics over the relevant
part of a polygon (residents, homes, forest, or cropland). Models supply polygon features via
precomputed `.npz`/`.parquet` files or a `us_polybench.pooling.Pooling` subclass; the benchmark
handles all spatial splits, ridge probing (`probe`), and reporting (`report`).
"""

__version__ = "0.1.0"
