"""The probes every method is scored by: ridge, and for MIND its Chunked Penalty (MIND+CP).

Ridge fits a linear model on a method's frozen polygon features, rescaled to [0, 1] with the
training min/max (as scikit-learn's `MinMaxScaler`) and centered, solved exactly. Its expensive
part, the eigendecomposition, depends only on the training features: it is computed once per
training set (`RidgeBasis`) and serves every penalty and target probed on it.

MIND+CP (MIND's `tikhonov_probe`): MIND-3072's embedding is nested (Matryoshka: its leading 64,
128, ..., 2048 dimensions were trained to stand alone), so dimension i is penalized by
beta^chunk(i), chunk(i) counting the nested widths below i, beta chosen with the penalty (beta 1,
plain ridge, included and first). On polygons the features are the pooled point embeddings (mean
and SD of the 3,072 dimensions, component quantiles, log area): dimension i's mean and SD take
chunk(i), the rest chunk 0. Penalizing feature j by g_j is ridge on the features divided by
sqrt(g_j), so one decomposition per beta serves every penalty.

A probe's candidates are hyperparameter values; `predict(candidates, features)` gives every
candidate's predictions from one fit.
"""

from __future__ import annotations

import numpy as np

ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0)  # the ridge penalties chosen among
CHUNK_BOUNDARIES = (64, 128, 256, 512, 1024, 2048)  # MIND's nested widths
CHUNK_BETAS = (1.0, 3.0, 10.0, 100.0, 1000.0)  # 1: plain ridge; the rest MIND's
EMBEDDING_WIDTH = 3072  # MIND-3072's
CP_GRID = tuple((beta, alpha) for beta in CHUNK_BETAS for alpha in ALPHAS)


class RidgeBasis:
    """The part of a ridge fit that depends only on the training features: with x the rescaled,
    centered features, x'x = V diag(eigenvalues) V', and for any alpha the coefficients are
    V diag(1 / (eigenvalues + alpha)) V'x'y."""

    def __init__(self, features: np.ndarray):
        features = features.astype(np.float64)
        self.low = features.min(axis=0)
        self.scale = features.max(axis=0) - self.low
        self.scale[self.scale == 0] = 1.0  # constant features, as in MinMaxScaler
        self.mean = self.rescale(features).mean(axis=0)
        centered = self.rescale(features) - self.mean
        eigenvalues, self.eigenvectors = np.linalg.eigh(centered.T @ centered)
        self.eigenvalues = np.maximum(eigenvalues, 0.0)  # x'x is positive semidefinite

    def rescale(self, features: np.ndarray) -> np.ndarray:
        """Features mapped with the training min/max, so training features span [0, 1]."""
        return (features.astype(np.float64) - self.low) / self.scale


class Ridge:
    """Exact ridge on the rescaled features, for every penalty (`ALPHAS` indexes)."""

    candidates = tuple(range(len(ALPHAS)))
    basis = RidgeBasis

    def __init__(self, basis: RidgeBasis, features: np.ndarray, targets: np.ndarray):
        self._basis = basis
        self._target_mean = targets.mean(axis=0)
        # V'x'y, (d, t). Centering y is enough: x'y is unchanged by centering x as well.
        cross = basis.rescale(features).T @ (targets - self._target_mean)
        self._projected = basis.eigenvectors.T @ cross

    def predict(self, candidates, features: np.ndarray) -> dict[int, np.ndarray]:
        """(n, t) predictions for each candidate."""
        centered = self._basis.rescale(features) - self._basis.mean
        out = {}
        for c in candidates:
            shrunk = self._projected / (self._basis.eigenvalues[:, None] + ALPHAS[c])
            out[c] = centered @ (self._basis.eigenvectors @ shrunk) + self._target_mean
        return out

    @staticmethod
    def describe(candidate: int) -> dict:
        return {"alpha": ALPHAS[candidate]}


def chunk_exponents(width: int) -> np.ndarray:
    """(width,) each pooled feature's chunk: its embedding dimension's for the mean and SD, 0 for
    the rest (quantiles, log area)."""
    chunk = np.searchsorted(np.asarray(CHUNK_BOUNDARIES), np.arange(EMBEDDING_WIDTH), side="right")
    exponents = np.zeros(width)
    exponents[:EMBEDDING_WIDTH] = chunk
    exponents[EMBEDDING_WIDTH : 2 * EMBEDDING_WIDTH] = chunk
    return exponents


class ChunkedBasis(RidgeBasis):
    """Rescaling and centering, and for each beta the eigendecomposition of the penalty-scaled
    centered Gram matrix."""

    def __init__(self, features: np.ndarray):
        features = features.astype(np.float64)
        self.low = features.min(axis=0)
        self.scale = features.max(axis=0) - self.low
        self.scale[self.scale == 0] = 1.0
        self.mean = self.rescale(features).mean(axis=0)
        centered = self.rescale(features) - self.mean
        gram = centered.T @ centered
        exponents = chunk_exponents(features.shape[1])
        self.by_beta = {}
        for beta in CHUNK_BETAS:
            weight = beta ** (-exponents / 2)  # penalty beta^chunk on a feature = its scale 1/sqrt
            eigenvalues, eigenvectors = np.linalg.eigh(weight[:, None] * gram * weight[None, :])
            self.by_beta[beta] = (weight, np.maximum(eigenvalues, 0.0), eigenvectors)


class ChunkedRidge:
    """MIND+CP: ridge with chunk-geometric penalties (`CP_GRID` indexes: beta, then alpha)."""

    candidates = tuple(range(len(CP_GRID)))
    basis = ChunkedBasis
    kept = 10  # bases kept by the benchmark (`probe.State`): each holds five d x d decompositions

    def __init__(self, basis: ChunkedBasis, features: np.ndarray, targets: np.ndarray):
        self._basis = basis
        self._target_mean = targets.mean(axis=0)
        cross = (basis.rescale(features) - basis.mean).T @ (targets - self._target_mean)
        self._projected = {beta: vectors.T @ (weight[:, None] * cross)
                           for beta, (weight, _, vectors) in basis.by_beta.items()}  # fmt: skip

    def predict(self, candidates, features: np.ndarray) -> dict[int, np.ndarray]:
        """(n, t) predictions for each candidate."""
        centered = self._basis.rescale(features) - self._basis.mean
        out, rotated = {}, {}
        for c in candidates:
            beta, alpha = CP_GRID[c]
            weight, eigenvalues, eigenvectors = self._basis.by_beta[beta]
            if beta not in rotated:
                rotated[beta] = (centered * weight) @ eigenvectors
            out[c] = rotated[beta] @ (self._projected[beta] / (eigenvalues[:, None] + alpha))
            out[c] = out[c] + self._target_mean
        return out

    @staticmethod
    def describe(candidate: int) -> dict:
        beta, alpha = CP_GRID[candidate]
        return {"alpha": alpha, "beta": beta}


PROBES = {"ridge": Ridge, "chunked": ChunkedRidge}
