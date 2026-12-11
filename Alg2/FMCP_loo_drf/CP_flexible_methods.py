' Non-interpretable methods yielding flexible/complex prediction sets'
from math import gamma
import numpy as np
from utils import qhat, _arr
from scipy.spatial.distance import cdist
from cp_timing import PhaseTimer

def unit_ball_volume(d):
    return np.pi ** (d / 2) / gamma(d / 2 + 1)


def mean_cov(model, X, ridge=1e-8):
    X = _arr(X)
    mean, cov = model.predict(X, return_cov=True)
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)

    if cov.ndim == 2:
        cov = np.repeat(cov[None, :, :], X.shape[0], axis=0)

    d = mean.shape[1]
    cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    cov = cov + ridge * np.eye(d)[None, :, :]
    return mean, cov

## Mahalanobis sub-scores helpers
def mahalanobis_sub_score(X, Y, group, model, ridge=1e-8):
    X = _arr(X)
    Y = _arr(Y)
    group = list(group)

    mean, cov = mean_cov(model, X, ridge=ridge)
    mean_g = mean[:, group]
    cov_g = cov[:, group, :][:, :, group]
    diff = Y[:, group] - mean_g

    scores = np.empty(X.shape[0], dtype=float)
    for i in range(X.shape[0]):
        scores[i] = diff[i] @ np.linalg.solve(cov_g[i], diff[i])
    return scores


def mahalanobis_sub_volume(X, group, q, model, ridge=1e-8):
    X = _arr(X)
    group = list(group)

    _, cov = mean_cov(model, X, ridge=ridge)
    cov_g = cov[:, group, :][:, :, group]
    d_g = len(group)
    det_cov = np.maximum(np.linalg.det(cov_g), 0.0)
    return unit_ball_volume(d_g) * float(q) ** (d_g / 2) * np.sqrt(det_cov)


def make_mahalanobis_volume(model, ridge=1e-8):
    def volume(X, group, q):
        return mahalanobis_sub_volume(X, group, q, model, ridge=ridge)

    return volume


def full_mahalanobis_score(X, Y, model, ridge=1e-8):
    Y = _arr(Y)
    full_group = tuple(range(Y.shape[1]))
    return mahalanobis_sub_score(X, Y, full_group, model, ridge=ridge)


def full_mahalanobis_volume(X, q, model, ridge=1e-8):
    _, cov = mean_cov(model, X, ridge=ridge)
    d = cov.shape[1]
    det_cov = np.maximum(np.linalg.det(cov), 0.0)
    return unit_ball_volume(d) * float(q) ** (d / 2) * np.sqrt(det_cov)

### log density score helpers

def _inverse_density(logp):
    'computes 1/p(y|x)'
    return np.exp(np.clip(-logp, a_min=None, a_max=700.0))


def density_score(model, X, Y):
    return -np.asarray(model.log_prob(_arr(X), _arr(Y)), dtype=float)


def log_prob_samples(model, X, samples):
    X = _arr(X)
    samples = _arr(samples)

    if samples.ndim != 3:
        raise ValueError(
            "samples must have shape (n_points, n_samples, y_dim)"
        )

    # Fast path provided by CachedDRF below.
    if hasattr(model, "log_prob_samples"):
        return model.log_prob_samples(X, samples)

    # Compatibility with models without the fast interface.
    n, n_samples, y_dim = samples.shape

    X_rep = np.repeat(X, n_samples, axis=0)
    Y_flat = samples.reshape(n * n_samples, y_dim)

    return np.asarray(
        model.log_prob(X_rep, Y_flat),
        dtype=float,
    ).reshape(n, n_samples)
# PCP score

def pcp_scores(
    X,
    Y,
    model,
    batch_size=32,
    n_pcp_samples=150,
    rng=None,
):
    all_scores = []
    all_centers = []

    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))

        centers = model.sample(
            X[start:stop],
            n_samples=n_pcp_samples,
            rng=rng,
        )

        distances = np.linalg.norm(
            Y[start:stop, None, :] - centers,
            axis=2,
        )

        all_scores.append(distances.min(axis=1))
        all_centers.append(centers)

    return (
        np.concatenate(all_scores),
        np.concatenate(all_centers, axis=0),
    )

def DR_CP(
    Xcal,
    Ycal,
    Xtest,
    Ytest,
    model,
    alpha=0.10,
    n_volume_samples=150,
    batch_size=64,
    seed=None,
):
    timer = PhaseTimer()
    Xcal = _arr(Xcal)
    Ycal = _arr(Ycal)
    Xtest = _arr(Xtest)
    Ytest = _arr(Ytest)

    scores_cal = density_score(model, Xcal, Ycal)
    q_final = qhat(scores_cal, 1 - alpha)

    timer.switch("test")
    scores_test = density_score(model, Xtest, Ytest)
    covered = scores_test <= q_final

    volumes = []
    for start in range(0, len(Xtest), batch_size):
        stop = min(start + batch_size, len(Xtest))
        X_batch = Xtest[start:stop]

        samples = model.sample(X_batch, n_samples=n_volume_samples)
        logp = log_prob_samples(model, X_batch, samples)
        inside = (-logp) <= q_final
        volumes.append((inside * _inverse_density(logp)).mean(axis=1))

    test_volume = np.concatenate(volumes)

    result = {
        "selected_partition": (tuple(range(Ycal.shape[1])),),
        "q_final": q_final,
        "coverage": covered.mean(),
        "covered": covered,
        "scores_test": scores_test,
        "balance": 0.0,
        "mean_volume": test_volume.mean(),
        "median_volume": float(np.median(test_volume)),
        "test_volume": test_volume,
        "method": "DRCP",
        "alpha": alpha,
        "n_volume_samples": n_volume_samples,
    }
    return timer.finish(result)


def PCP(
    Xcal,
    Ycal,
    Xtest,
    Ytest,
    model,
    alpha=0.10,
    n_pcp_samples=150,
    n_volume_samples=150,
    batch_size=64,
    seed=None,
):
    timer = PhaseTimer()
    Xcal = _arr(Xcal)
    Ycal = _arr(Ycal)
    Xtest = _arr(Xtest)
    Ytest = _arr(Ytest)

    
    scores_cal, _ = pcp_scores(Xcal, Ycal,model,batch_size=batch_size,n_pcp_samples=n_pcp_samples)
    q_final = qhat(scores_cal, 1 - alpha)

    timer.switch("test")
    scores_test, test_centers = pcp_scores(Xtest, Ytest,model,batch_size=batch_size,n_pcp_samples=n_pcp_samples)
    covered = scores_test <= q_final

    volumes = []
    for start in range(0, len(Xtest), batch_size):
        stop = min(start + batch_size, len(Xtest))
        X_batch = Xtest[start:stop]
        centers = test_centers[start:stop]

        samples = model.sample(X_batch, n_samples=n_volume_samples)
        inside = np.empty(samples.shape[:2], dtype=bool)

        for j in range(len(X_batch)):
            distances = cdist(
                samples[j],
                centers[j],
                metric="euclidean",
            )
            inside[j] = distances.min(axis=1) <= q_final
        logp = log_prob_samples(model, X_batch, samples)
        volumes.append((inside * _inverse_density(logp)).mean(axis=1))

    test_volume = np.concatenate(volumes)

    result = {
        "selected_partition": (tuple(range(Ycal.shape[1])),),
        "q_final": q_final,
        "coverage": covered.mean(),
        "covered": covered,
        "scores_test": scores_test,
        "balance": 0.0,
        "mean_volume": test_volume.mean(),
        "median_volume": float(np.median(test_volume)),
        "test_volume": test_volume,
        "method": "PCP",
        "alpha": alpha,
        "n_pcp_samples": n_pcp_samples,
        "n_volume_samples": n_volume_samples,
    }
    return timer.finish(result)


def MAHA_full(
    Xcal,
    Ycal,
    Xtest,
    Ytest,
    model,
    alpha=0.10,
):

    timer = PhaseTimer()
    Xcal = _arr(Xcal)
    Ycal = _arr(Ycal)
    Xtest = _arr(Xtest)
    Ytest = _arr(Ytest)

    scores_cal = full_mahalanobis_score(Xcal, Ycal, model)
    q_final = qhat(scores_cal, 1 - alpha)

    timer.switch("test")
    scores_test = full_mahalanobis_score(Xtest, Ytest, model)
    covered = scores_test <= q_final

    volumes = full_mahalanobis_volume(Xtest, q_final, model)

    result = {
        "selected_partition": (tuple(range(Ycal.shape[1])),),
        "q_final": q_final,
        "coverage": covered.mean(),
        "covered": covered,
        "mean_volume": volumes.mean(),
        "median_volume": float(np.median(volumes)),
        "test_volume": volumes,
        "method": "MAHA_full",
        "alpha": alpha,
    }
    return timer.finish(result)
