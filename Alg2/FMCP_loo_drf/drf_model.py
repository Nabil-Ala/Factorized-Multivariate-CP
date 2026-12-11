import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
from drforest import DistributionalRandomForest


DEFAULT_SIGMA_GRID = np.logspace(-2, 2, 20)


class DRFDensity:
    """
    DRF-weighted Gaussian mixture for Y | X.

    fit, predict, predict(..., return_cov=True), sample, and log_prob.
    """

    def __init__(
        self,
        sigma=0.1,
        tune_sigma=False,
        sigma_grid=None,
        val_size=0.20,
        seed=0,
        ridge=1e-10,
        **drf_kwargs,
    ):
        if sigma == "tune":
            tune_sigma = True

        self.sigma = None if tune_sigma else float(sigma)
        self.tune_sigma = bool(tune_sigma)
        if sigma_grid is None:
            sigma_grid = DEFAULT_SIGMA_GRID
        self.sigma_grid = tuple(float(s) for s in sigma_grid)
        self.val_size = val_size
        self.seed = seed
        self.ridge = ridge
        self.rng = np.random.default_rng(seed)

        defaults = {
            "criterion": "cart",
            "n_estimators": 1500,
            "min_samples_leaf": 15,
            "random_state": seed,
        }
        defaults.update(drf_kwargs)
        self.drf_kwargs = defaults

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        if self.tune_sigma:
            self.sigma, self.tuning_table_ = self._tune_sigma(X, Y)
        else:
            self.tuning_table_ = pd.DataFrame({
                "sigma": [self.sigma],
                "val_nll": [np.nan],
                "error": [None],
            })

        self.model = DistributionalRandomForest(**self.drf_kwargs)
        self.model.fit(X, Y)
        self._store_training_responses(Y)
        return self

    def predict(self, X, return_cov=False):
        X = np.asarray(X, dtype=float)
        W = self.model.predict_weights(X)
        mean = np.asarray(W @ self.Y)

        if not return_cov:
            return mean

        second = np.asarray(W @ self.YY).reshape(-1, self.d, self.d)
        cov = second - np.einsum("ni,nj->nij", mean, mean)
        cov = cov + (self.sigma**2 + self.ridge) * np.eye(self.d)
        cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))

        return mean, cov

    def sample(self, X, n_samples=1, rng=None):
        X = np.asarray(X, dtype=float)
        single_x = X.ndim == 1
        if single_x:
            X = X.reshape(1, -1)

        rng = self._get_rng(rng)
        W = self.model.predict_weights(X).tocsr()
        samples = np.empty((len(X), n_samples, self.d))

        for j in range(len(X)):
            a, b = W.indptr[j], W.indptr[j + 1]
            idx = W.indices[a:b]
            w = W.data[a:b].astype(float, copy=True)
            w = w / w.sum()

            centers = self.Y[rng.choice(idx, size=n_samples, p=w)]
            noise = self.sigma * rng.normal(size=(n_samples, self.d))
            samples[j] = centers + noise

        return samples[0] if single_x else samples

    def log_prob(self, X, Y):
        return self._log_prob_with_model(self.model, self.Y, X, Y, self.sigma)

    def _store_training_responses(self, Y):
        self.Y = np.asarray(Y, dtype=float)
        self.d = self.Y.shape[1]
        self.YY = np.einsum("ni,nj->nij", self.Y, self.Y).reshape(len(self.Y), -1)
    def _tune_sigma(self, X, Y):
        sigmas = np.asarray(
            self.sigma_grid,
            dtype=float,
        )

        if (
            sigmas.size == 0
            or not np.isfinite(sigmas).all()
            or (sigmas <= 0).any()
        ):
            raise ValueError(
                "sigma_grid must contain positive finite bandwidths."
            )

        X_fit, X_val, Y_fit, Y_val = train_test_split(
            X,
            Y,
            test_size=self.val_size,
            random_state=self.seed,
        )

        forest = DistributionalRandomForest(
            **self.drf_kwargs
        )
        forest.fit(X_fit, Y_fit)

        # Compute the validation weights once for the entire grid.
        W = forest.predict_weights(X_val).tocsr()

        d = Y_fit.shape[1]

        const = (
            -0.5 * d * np.log(2 * np.pi)
            - d * np.log(sigmas)
        )

        logp = np.empty(
            (len(Y_val), len(sigmas))
        )

        for j in range(len(Y_val)):
            a, b = W.indptr[j:j + 2]
            idx = W.indices[a:b]

            w = W.data[a:b].astype(
                float, copy=True
            )
            w /= w.sum()

            # These distances are also shared across bandwidths.
            distance2 = np.sum(
                (Y_val[j] - Y_fit[idx]) ** 2,
                axis=1,
            )

            logp[j] = const + logsumexp(
                np.log(w)[None, :]
                - distance2[None, :]
                / (2 * sigmas[:, None] ** 2),
                axis=1,
            )

        nll = -logp.mean(axis=0)
        finite = np.isfinite(nll)

        if not finite.any():
            raise RuntimeError(
                "Every bandwidth candidate has nonfinite validation NLL."
            )

        table = pd.DataFrame({
            "sigma": sigmas,
            "val_nll": np.where(finite, nll, np.inf),
            "error": [
                None if ok else "Nonfinite validation NLL"
                for ok in finite
            ],
        })

        table = table.sort_values(
            "val_nll",
            kind="stable",
        ).reset_index(drop=True)

        return float(table.loc[0, "sigma"]), table
    

    @staticmethod
    def _log_prob_with_model(model, Y_train, X, Y, sigma):
        Y_train = np.asarray(Y_train, dtype=float)
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        d = Y_train.shape[1]
        W = model.predict_weights(X).tocsr()
        const = -0.5 * d * np.log(2 * np.pi) - d * np.log(sigma)
        lp = np.empty(len(Y))

        for j in range(len(Y)):
            a, b = W.indptr[j], W.indptr[j + 1]
            idx = W.indices[a:b]
            w = W.data[a:b].astype(float, copy=True)
            w = w / w.sum()

            diff = (Y[j] - Y_train[idx]) / sigma
            log_kernel = const - 0.5 * np.sum(diff**2, axis=1)
            lp[j] = logsumexp(np.log(w) + log_kernel)

        return lp

    def _get_rng(self, rng):
        if rng is None:
            return self.rng
        if isinstance(rng, np.random.Generator):
            return rng
        return np.random.default_rng(rng)


def make_drf_model(
    seed=0,
    sigma="tune",
    sigma_grid=None,
    criterion="cart",
    n_estimators=500,
    min_samples_leaf=15,
    **drf_kwargs,
):
    return DRFDensity(
        sigma=sigma,
        tune_sigma=(sigma == "tune"),
        sigma_grid=sigma_grid,
        seed=seed,
        criterion=criterion,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
        **drf_kwargs,
    )
