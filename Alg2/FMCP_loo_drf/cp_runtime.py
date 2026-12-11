"""Bounded, per-model caches for deterministic conformal calculations."""

from collections import OrderedDict
from hashlib import blake2b

import numpy as np
from scipy.special import logsumexp

from CP_flexible_methods import (
    mahalanobis_sub_score,
    mean_cov,
    unit_ball_volume,
)


def _array_key(value):
    # Content keys also recognize equal DataFrames, slices, and array copies.
    array = np.ascontiguousarray(value, dtype=float)
    digest = blake2b(array, digest_size=32).digest()
    return array.shape, digest


class _ByteCache:
    """LRU cache bounded by array storage and number of entries."""

    def __init__(self, max_bytes, max_entries=256):
        self.max_bytes = int(max_bytes)
        if self.max_bytes < 0:
            raise ValueError("Cache size must be nonnegative.")
        self.max_entries = max_entries
        self.clear()

    def clear(self):
        self.items = OrderedDict()
        self.nbytes = 0

    def get(self, key):
        entry = self.items.get(key)
        if entry is None:
            return None
        self.items.move_to_end(key)
        return entry[0]

    def put(self, key, value):
        if hasattr(value, "indptr"):
            size = value.data.nbytes + value.indices.nbytes + value.indptr.nbytes
        else:
            size = value.nbytes
        if self.max_bytes == 0 or size > self.max_bytes:
            return
        old = self.items.pop(key, None)
        if old is not None:
            self.nbytes -= old[1]
        while self.items and (
            self.nbytes + size > self.max_bytes
            or len(self.items) >= self.max_entries
        ):
            _, (_, removed_size) = self.items.popitem(last=False)
            self.nbytes -= removed_size
        self.items[key] = value, size
        self.nbytes += size


class CachedDRF:
    """Wrap a fitted DRFDensity without caching or reseeding random draws.

    Weight storage is capped at 64 MiB and numerical results at 32 MiB by
    default. These limits cover cached arrays, not the forest or total process
    memory. Entries are evicted when full and are never shared between models.
    Density evaluation chunks its temporary arrays instead of repeating X for
    every Monte Carlo sample.

    Refit through this wrapper to clear the cache. Replacing the underlying
    fitted forest or changing sigma/ridge also invalidates it automatically.
    Call clear_cache() after any in-place edits to fitted model internals.
    """

    def __init__(
        self,
        base,
        weight_cache_bytes=64 * 1024**2,
        result_cache_bytes=32 * 1024**2,
    ):
        self.base = base
        self._weight_cache = _ByteCache(weight_cache_bytes)
        self._result_cache = _ByteCache(result_cache_bytes)
        self._state = self._model_state()

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def rng(self):
        return self.base.rng

    @rng.setter
    def rng(self, value):
        self.base.rng = value

    @property
    def sigma(self):
        return self.base.sigma

    @sigma.setter
    def sigma(self, value):
        self.base.sigma = value

    @property
    def ridge(self):
        return self.base.ridge

    @ridge.setter
    def ridge(self, value):
        self.base.ridge = value

    def _model_state(self):
        return (
            id(self.base.model), id(self.base.Y), id(self.base.YY),
            self.base.sigma, self.base.ridge,
        )

    def clear_cache(self):
        self._weight_cache.clear()
        self._result_cache.clear()
        self._state = self._model_state()

    def _sync_state(self):
        if self._state != self._model_state():
            self.clear_cache()

    def fit(self, X, Y):
        self.clear_cache()
        self.base.fit(X, Y)
        self.clear_cache()
        return self

    def cache_info(self):
        self._sync_state()
        return {
            "weight_bytes": self._weight_cache.nbytes,
            "weight_limit_bytes": self._weight_cache.max_bytes,
            "result_bytes": self._result_cache.nbytes,
            "result_limit_bytes": self._result_cache.max_bytes,
            "weight_entries": len(self._weight_cache.items),
            "result_entries": len(self._result_cache.items),
        }

    def _weights(self, X, key=None):
        self._sync_state()
        if key is None:
            key = _array_key(X)
        weights = self._weight_cache.get(key)
        if weights is None:
            weights = self.base.model.predict_weights(X).tocsr()
            self._weight_cache.put(key, weights)
        return weights

    def predict(self, X, return_cov=False):
        self._sync_state()
        X = np.asarray(X, dtype=float)
        key = _array_key(X)
        mean = self._result_cache.get(("mean", key))
        cov = self._result_cache.get(("cov", key)) if return_cov else None
        if mean is None or (return_cov and cov is None):
            weights = self._weights(X, key)
            if mean is None:
                mean = np.asarray(weights @ self.Y)
                self._result_cache.put(("mean", key), mean)
            if return_cov and cov is None:
                second = np.asarray(weights @ self.YY).reshape(-1, self.d, self.d)
                cov = second - np.einsum("ni,nj->nij", mean, mean)
                cov = cov + (self.sigma**2 + self.ridge) * np.eye(self.d)
                cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
                self._result_cache.put(("cov", key), cov)
        # Callers may modify their predictions without corrupting the cache.
        if return_cov:
            return mean.copy(), cov.copy()
        return mean.copy()

    def sample(self, X, n_samples=1, rng=None):
        X = np.asarray(X, dtype=float)
        single_x = X.ndim == 1
        if single_x:
            X = X.reshape(1, -1)
        rng = self.base._get_rng(rng)
        weights = self._weights(X)
        samples = np.empty((len(X), n_samples, self.d))
        # Keep exactly the original order of choice() and normal() calls.
        for j in range(len(X)):
            a, b = weights.indptr[j], weights.indptr[j + 1]
            idx = weights.indices[a:b]
            w = weights.data[a:b].astype(float, copy=True)
            w = w / w.sum()
            centers = self.Y[rng.choice(idx, size=n_samples, p=w)]
            noise = self.sigma * rng.normal(size=(n_samples, self.d))
            samples[j] = centers + noise
        return samples[0] if single_x else samples

    def log_prob(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        return self.log_prob_samples(X, Y[:, None, :])[:, 0]

    def log_prob_samples(self, X, samples):
        X = np.asarray(X, dtype=float)
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 3 or samples.shape[0] != len(X) or samples.shape[2] != self.d:
            raise ValueError("samples must have shape (n_points, n_samples, y_dim)")
        weights = self._weights(X)
        const = -0.5 * self.d * np.log(2 * np.pi) - self.d * np.log(self.sigma)
        logp = np.empty(samples.shape[:2])
        for j in range(len(X)):
            a, b = weights.indptr[j], weights.indptr[j + 1]
            idx = weights.indices[a:b]
            w = weights.data[a:b].astype(float, copy=True)
            w = w / w.sum()
            logw = np.log(w)
            centers = self.Y[idx]
            # Aim for <= 8 MiB of temporary storage, with at least one sample.
            bytes_per_sample = 8 * max(1, len(idx)) * (self.d + 4)
            chunk_size = max(1, min(128, (8 * 1024**2) // bytes_per_sample))
            for start in range(0, samples.shape[1], chunk_size):
                stop = min(start + chunk_size, samples.shape[1])
                diff = samples[j, start:stop, None, :] - centers[None, :, :]
                diff /= self.sigma
                np.square(diff, out=diff)
                log_kernel = const - 0.5 * np.sum(diff, axis=2)
                logp[j, start:stop] = logsumexp(logw[None, :] + log_kernel, axis=1)
        return logp

    def fmcp_score(self, X, Y, group, model, ridge=1e-8):
        if model is not self:
            return mahalanobis_sub_score(X, Y, group, model, ridge=ridge)
        self._sync_state()
        group = tuple(group)
        key = ("score", _array_key(X), _array_key(Y), group, float(ridge))
        scores = self._result_cache.get(key)
        if scores is None:
            scores = mahalanobis_sub_score(X, Y, group, model, ridge=ridge)
            self._result_cache.put(key, scores)
        return scores.copy()

    def fmcp_volume(self, X, group, q, ridge=1e-8):
        self._sync_state()
        group = tuple(group)
        key = ("sqrt_det", _array_key(X), group, float(ridge))
        sqrt_det = self._result_cache.get(key)
        if sqrt_det is None:
            _, cov = mean_cov(self, X, ridge=ridge)
            indices = list(group)
            cov_g = cov[:, indices, :][:, :, indices]
            sqrt_det = np.sqrt(np.maximum(np.linalg.det(cov_g), 0.0))
            self._result_cache.put(key, sqrt_det)
        d_g = len(group)
        # Only the geometry is cached: q is recalculated by each FMCP method.
        return unit_ball_volume(d_g) * float(q) ** (d_g / 2) * sqrt_det
