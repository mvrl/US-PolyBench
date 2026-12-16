"""Point encoders pooled over polygons: each runs at a polygon's interior points (`points`) and is
pooled into one region embedding, the same summary for every encoder:

- mean (d) and SD (d) of the point embeddings;
- the 10th, 25th, 50th, 75th, and 90th percentiles of their top `COMPONENTS` principal components,
  fitted once per encoder on a fixed sample of points (`component-sample.npy`), never on labels;
- log10 of the polygon's outline area.

    us-polybench embed satclip zcta-conus-s0 [--device cuda] [--weights PATH]

writes `<cache>/features/<encoder>/<bank>.npz` for every polygon the bank's splits use, which the
methods of the same name then read (`mind-cp`: MIND's features probed by MIND+CP).

| Encoder | Points | Point embedding | Weights |
|---|---|---|---|
| `satclip` | 512 | SatCLIP ViT16-L40, 256-d | microsoft/satclip (`satclip-vit16-l40.ckpt`) |
| `tte` | 512 | TTE, 512-d, L2-normalized | MVRL/TTE (`config.json`, `model.safetensors`) |
| `mind` | 512 | MIND, 3,072-d | taylor-geospatial/MIND (`mind.safetensors`) |
| `geoclip` | 2,048 | GeoCLIP's location encoder, 512-d | the `geoclip` package's |
| `climplicit` | 512 | Climplicit, 1,024-d | Jobedo/climplicit, through `rshf` |

SatCLIP, MIND, GeoCLIP, and Climplicit are embedded by MIND's own code (its repository at
`MIND_COMMIT`, cloned to `$MIND_ROOT`), as MIND's CoordBench does; TTE by its vendored model
(`us_polybench._vendor.tte`). The points per polygon are the fewest at which each encoder's pooled
features are reliable. Weights files are checked against the hashes the paper's runs used.

MIND and TTE run with TF32 matrix products, as the paper's features were made (on an H100): on an
H100 they reproduce them exactly; another GPU type changes them slightly (on an A100, by up to 2%
of a feature's range in 0.2% of MIND's entries). The other encoders match on any GPU.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from us_polybench import data
from us_polybench.pooling import Stored

COMPONENTS = 16
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
ENCODER_BATCH = 65_536  # points per call of an encoder
POLYGON_BLOCK = 4096  # polygons whose points are drawn at once
POOL_VALUES = 1 << 28  # point-embedding values encoded and pooled at once (MIND: 170 polygons)
WIDE = 1024  # wider point embeddings have their covariance formed on the GPU
MIND_COMMIT = "509ad0b5b63d4d6736874f3df505494c3620998a"  # github.com/taylor-geospatial/mind
COMPONENT_SAMPLE_SHA256 = "4f3f30e60731b5acb1a9f518025a83dcbe0c677f8534653ddc96717d08d72659"


@dataclass(frozen=True)
class Encoder:
    points: int  # per polygon
    precision: str  # torch's float32 matmul precision the paper's features were made with
    weights: dict  # file name -> sha256 (in the folder passed as --weights)


ENCODERS = {
    "satclip": Encoder(512, "highest", {"satclip-vit16-l40.ckpt":
        "c54c794cb8f95d4a141506656581240008570194b309c91217d86a6d4da5399f"}),
    "tte": Encoder(512, "high", {
        "config.json": "ca1b2cb4e31c0302beeeead06cba213ea0561dcc605246ddf9fb6e83f30d9fea",
        "model.safetensors": "a3e6fabf7f72d6943887d9cb5fd58ea45138267af31716489616f75e2fd47aae"}),
    "mind": Encoder(512, "high", {"mind.safetensors":
        "c59106a343c683ecc472792cf8d9a60ac89ec999ecf6ff2a18df41e8e3264459"}),
    "geoclip": Encoder(2048, "highest", {}),
    "climplicit": Encoder(512, "highest", {}),
}  # fmt: skip
METHODS = {**{name: (name, "ridge") for name in ENCODERS}, "mind-cp": ("mind", "chunked")}


def method(name: str) -> Stored:
    """A point encoder's row: its stored pooled features, by ridge (or MIND+CP)."""
    encoder, probe = METHODS[name]
    return Stored(data.cache_root() / "features" / encoder, probe)


# --- Embedding a bank ---


def embed(name: str, bank: str, device: str = "cpu", weights: Path | None = None) -> Path:
    """Write the encoder's pooled features of every polygon the bank's splits use."""
    from us_polybench.points import points

    encode = encoder(name, device, weights)
    components = fitted_components(name, encode, device)
    ids = used_polygons(bank)
    area = data.outline_areas(bank, ids)
    count = ENCODERS[name].points
    rows = max(1, POOL_VALUES // (count * components.directions.shape[1]))
    parts = []
    for start in range(0, len(ids), POLYGON_BLOCK):
        block = slice(start, start + POLYGON_BLOCK)
        latlon = points(bank, ids[block], count).astype(np.float64)
        for first in range(0, len(latlon), rows):  # each polygon pooled on its own: same values
            chunk = latlon[first:first + rows]
            encoded = encode(chunk.reshape(-1, 2)).reshape(len(chunk), count, -1)
            parts.append(region_embedding(encoded, area[block][first:first + rows], components,
                                          device))  # fmt: skip
        print(f"{name} {bank}: {min(start + POLYGON_BLOCK, len(ids))} of {len(ids)}", flush=True)
    out = data.cache_root() / "features" / name / f"{bank}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez(partial, polygon_id=ids, features=np.concatenate(parts).astype(np.float32))
    partial.replace(out)
    return out


def used_polygons(bank: str) -> np.ndarray:
    """Sorted ids of every polygon in any of the bank's splits."""
    import pandas as pd

    paths = sorted((data.root() / "splits" / bank).glob("*/*deg-fold[0-9].parquet"))
    ids = [pd.read_parquet(p, columns=["polygon_id"]).polygon_id.to_numpy(str) for p in paths]
    return np.unique(np.concatenate(ids))


@dataclass(frozen=True)
class Components:
    """The top principal directions of an encoder's point embeddings."""

    mean: np.ndarray  # (d,)
    directions: np.ndarray  # (COMPONENTS, d), orthonormal rows

    @classmethod
    def fit(cls, points: np.ndarray, device: str = "cpu") -> Components:
        """Fit to (m, d) sample point embeddings: the covariance in float64, formed on a GPU
        `device` for embeddings wider than `WIDE` (MIND's), else by numpy; eigenvectors by
        numpy."""
        if points.shape[1] > WIDE and device.startswith("cuda"):
            import torch

            values = torch.as_tensor(points, device=device, dtype=torch.float64)
            mean = values.mean(0)
            centered = values - mean
            covariance = (centered.T @ centered / (len(values) - 1)).cpu().numpy()
            mean = mean.cpu().numpy()
        else:
            points = points.astype(np.float64)
            mean = points.mean(0)
            covariance = np.cov(points - mean, rowvar=False)
        _, vectors = np.linalg.eigh(covariance)
        return cls(mean, vectors[:, ::-1][:, :COMPONENTS].T.copy())


def fitted_components(name: str, encode, device: str) -> Components:
    """The encoder's components, fitted once on the component sample and kept in the cache."""
    path = data.cache_root() / "features" / name / "components.npz"
    if not path.exists():
        sample = data.root() / "component-sample.npy"
        if data.sha256(sample) != COMPONENT_SAMPLE_SHA256:
            raise ValueError(f"{sample}: not the component sample the paper's runs used")
        fitted = Components.fit(encode(np.load(sample).astype(np.float64)), device)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.partial.npz")
        np.savez(partial, mean=fitted.mean, directions=fitted.directions)
        partial.replace(path)
    with np.load(path) as z:
        return Components(z["mean"], z["directions"])


def region_embedding(points, area_km2: np.ndarray, components: Components, device: str):
    """(n, 2d + COMPONENTS * len(QUANTILES) + 1) from (n, k, d) point embeddings, in float64."""
    import torch

    values = torch.as_tensor(points, device=device).double()
    center = torch.as_tensor(components.mean, device=device)
    directions = torch.as_tensor(components.directions, device=device)
    scores = (values - center) @ directions.T  # (n, k, COMPONENTS)
    levels = torch.tensor(QUANTILES, dtype=torch.float64, device=device)
    quantiles = torch.quantile(scores, levels, dim=1)  # (q, n, COMPONENTS), numpy's "linear"
    blocks = [values.mean(1), values.std(1, correction=0),
              quantiles.permute(1, 2, 0).reshape(len(values), -1)]  # fmt: skip
    area = torch.as_tensor(np.log10(area_km2.astype(np.float64)), device=device)[:, None]
    return torch.cat([*blocks, area], dim=1).cpu().numpy()


# --- The encoders ---


def encoder(name: str, device: str, weights: Path | None = None):
    """(m, 2) latitude/longitude -> (m, d) float32, in batches."""
    import torch

    spec = ENCODERS[name]
    torch.set_float32_matmul_precision(spec.precision)
    folder = checked_weights(name, weights)
    one = {"satclip": _satclip, "tte": _tte, "mind": _mind, "geoclip": _geoclip,
           "climplicit": _climplicit}[name](folder, device)  # fmt: skip
    return lambda latlon: np.concatenate([one(latlon[s:s + ENCODER_BATCH])
                                          for s in range(0, len(latlon), ENCODER_BATCH)])


def checked_weights(name: str, weights: Path | None) -> Path | None:
    """The folder of the encoder's weights files, each checked against its recorded hash."""
    files = ENCODERS[name].weights
    if not files:
        return None
    if weights is None:
        raise ValueError(f"{name}: pass --weights, the folder holding {', '.join(files)}")
    folder = Path(weights)
    for file, expected in files.items():
        if data.sha256(folder / file) != expected:
            raise ValueError(f"{folder / file}: not the weights the paper's runs used")
    return folder


@cache
def mind_embedders():
    """MIND's `mind.eval.embedders`, from its repository at `MIND_COMMIT` (`$MIND_ROOT`)."""
    import subprocess

    root = Path(os.environ.get("MIND_ROOT", "external/mind")).resolve()
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()  # fmt: skip
    if head != MIND_COMMIT:
        raise RuntimeError(f"{root} is at {head or 'nothing'}, not MIND's {MIND_COMMIT}: "
                           f"git clone https://github.com/taylor-geospatial/mind {root} && "
                           f"git -C {root} checkout {MIND_COMMIT}")  # fmt: skip
    for path in (root / "src", root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from mind.eval import embedders

    return embedders


def _satclip(folder: Path, device: str):
    path = str(folder / "satclip-vit16-l40.ckpt")
    return lambda ll: mind_embedders().embed_satclip(path, ll[:, 0], ll[:, 1], device=device)


def _mind(folder: Path, device: str):
    path = str(folder / "mind.safetensors")
    return lambda ll: mind_embedders().embed_ours(path, ll[:, 0], ll[:, 1], feature="pooled",
                                                  device=device)  # fmt: skip


def _geoclip(folder, device: str):
    return lambda ll: mind_embedders().embed_geoclip(ll[:, 0], ll[:, 1], device=device)


def _climplicit(folder, device: str):
    return lambda ll: mind_embedders().embed_climplicit(ll[:, 0], ll[:, 1], device=device)


def _tte(folder: Path, device: str):
    import json

    import torch
    from safetensors.torch import load_file

    from us_polybench._vendor.tte import TTE

    model = TTE(**json.loads((folder / "config.json").read_text()))
    model.load_state_dict(load_file(str(folder / "model.safetensors")))
    model.normalize = True
    model = model.to(device).eval()

    @torch.inference_mode()
    def encode(latlon: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(latlon.astype(np.float32), device=device)
        parts = [model(x[s:s + 4096]).float().cpu() for s in range(0, len(x), 4096)]
        return torch.cat(parts).numpy()

    return encode
