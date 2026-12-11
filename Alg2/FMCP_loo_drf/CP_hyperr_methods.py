' CP methods yielding hyperretangular prediction sets'
import numpy as np
from utils import JCS,qhat,_arr
from cp_timing import PhaseTimer


def marginal_quantiles_from_model(samples, tau_lo, tau_hi):
    """Return marginal lower/upper quantiles from conditional samples."""
    samples = _arr(samples)
    if samples.ndim != 3:
        raise ValueError("samples must be shape (n_points, n_samples, y_dim)")

    q_lo = np.quantile(samples, tau_lo, axis=1)
    q_hi = np.quantile(samples, tau_hi, axis=1)
    return q_lo, q_hi

def cqr_scores_per_dim(Y, lower_quantiles, upper_quantiles):
    Y = _arr(Y)
    lower_quantiles = _arr(lower_quantiles)
    upper_quantiles = _arr(upper_quantiles)

    return np.maximum(
        lower_quantiles - Y,
        Y - upper_quantiles,
    )



####  METHODS


def max_rank(
    Xcal,
    Ycal,
    Xtest,
    Ytest,
    model,
    alpha=0.10,
    method="Max-Rank",
):
    """Hyperrectangle baseline using absolute residuals and Max-Rank calibration."""

    timer = PhaseTimer()
    Xcal = _arr(Xcal)
    Ycal = _arr(Ycal)
    Xtest = _arr(Xtest)
    Ytest = _arr(Ytest)

    preds_cal = model.predict(Xcal)
    timer.switch("test")
    preds_test = model.predict(Xtest)

    timer.switch("calibration")
    if isinstance(preds_cal, tuple):
        preds_cal = preds_cal[0]
    timer.switch("test")
    if isinstance(preds_test, tuple):
        preds_test = preds_test[0]

    timer.switch("calibration")
    preds_cal = np.asarray(preds_cal)
    timer.switch("test")
    preds_test = np.asarray(preds_test)

    timer.switch("calibration")
    residuals_cal = np.abs(Ycal - preds_cal)

    quantiles = JCS(residuals_cal, alpha=alpha, method=method)

    timer.switch("test")
    lower_bounds = preds_test - quantiles
    upper_bounds = preds_test + quantiles

    inside = (Ytest >= lower_bounds) & (Ytest <= upper_bounds)
    covered = np.all(inside, axis=1)

    coverages_per_dim = inside.mean(axis=0)
    balance = np.max(np.abs(coverages_per_dim - coverages_per_dim.mean()))

    test_volume = np.prod(upper_bounds - lower_bounds, axis=1)

    d = Ycal.shape[1]
    selected_partition = tuple((j,) for j in range(d))

    result = {
        "selected_partition": selected_partition,
        "quantiles": quantiles,
        "coverage": covered.mean(),
        "covered": covered,
        "coverages_per_dim": coverages_per_dim,
        "balance": balance,
        "mean_volume": test_volume.mean(),
        "median_volume": float(np.median(test_volume)),
        "test_volume": test_volume,
        "lower_bounds": lower_bounds,
        "upper_bounds": upper_bounds,
        "method": method,
        "alpha": alpha,
    }
    return timer.finish(result)



def M_CP(
    Xcal,
    Ycal,
    Xtest,
    Ytest,
    model,
    alpha=0.10,
    method="Max-Agg",
    n_samples=200,
    seed=None,
):
    """Marginal CQR hyperrectangle baseline."""

    timer = PhaseTimer()
    Xcal = _arr(Xcal)
    Ycal = _arr(Ycal)
    Xtest = _arr(Xtest)
    Ytest = _arr(Ytest)

    tau_lo = alpha / 2
    tau_hi = 1 - alpha / 2

    samples_cal = model.sample(Xcal, n_samples=n_samples)
    timer.switch("test")
    samples_test = model.sample(Xtest, n_samples=n_samples)

    timer.switch("calibration")
    q_lo_cal, q_hi_cal = marginal_quantiles_from_model(samples_cal, tau_lo, tau_hi)

    scores_cal = cqr_scores_per_dim(
        Ycal,
        q_lo_cal,
        q_hi_cal,
    )

    q_hat = JCS(scores_cal, alpha=alpha, method=method)

    timer.switch("test")
    q_lo_test, q_hi_test = marginal_quantiles_from_model(samples_test, tau_lo, tau_hi)

    lower_bounds = q_lo_test - q_hat
    upper_bounds = q_hi_test + q_hat

    inside = (Ytest >= lower_bounds) & (Ytest <= upper_bounds)
    covered = np.all(inside, axis=1)

    coverages_per_dim = inside.mean(axis=0)
    balance = np.max(np.abs(coverages_per_dim - coverages_per_dim.mean()))

    widths = np.maximum(upper_bounds - lower_bounds, 0.0)
    test_volume = np.prod(widths, axis=1)
    d = Ycal.shape[1]
    selected_partition = tuple((j,) for j in range(d))

    result = {
        "selected_partition": selected_partition,
        "q_final": q_hat,
        "coverage": covered.mean(),
        "covered": covered,
        "coverages_per_dim": coverages_per_dim,
        "balance": balance,
        "mean_volume": test_volume.mean(),
        "median_volume": float(np.median(test_volume)),
        "test_volume": test_volume,
        "lower_bounds": lower_bounds,
        "upper_bounds": upper_bounds,
        "q_lo_test": q_lo_test,
        "q_hi_test": q_hi_test,
        "method": method,
        "alpha": alpha,
    }
    return timer.finish(result)


def CHR_residuals(
    Xcal,
    Ycal,
    Xtest,
    Ytest,
    model,
    alpha=0.10,
    reference_dim=0,
    seed=0,
    eps=1e-6,
    shuffle=True,
):
    """
    Point-residual CHR.

    Equivalent to signed-error CHR when the initial widths are positive
    and the numerical floor is inactive.
    """
    timer = PhaseTimer()
    Xcal, Ycal = _arr(Xcal), _arr(Ycal)
    Xtest, Ytest = _arr(Xtest), _arr(Ytest)

    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and strictly positive.")

    if len(Ycal) < 2:
        raise ValueError("CHR needs two nonempty calibration folds.")

    pred_cal = model.predict(Xcal)
    timer.switch("test")
    pred_test = model.predict(Xtest)

    timer.switch("calibration")
    if isinstance(pred_cal, tuple):
        pred_cal = pred_cal[0]
    timer.switch("test")
    if isinstance(pred_test, tuple):
        pred_test = pred_test[0]

    timer.switch("calibration")
    pred_cal = np.asarray(pred_cal)
    timer.switch("test")
    pred_test = np.asarray(pred_test)

    timer.switch("calibration")
    n, d = Ycal.shape

    if not 0 <= reference_dim < d:
        raise ValueError("reference_dim is out of range.")

    if shuffle:
        idx = np.random.default_rng(seed).permutation(n)
    else:
        idx = np.arange(n)

    first = idx[:n // 2]
    final = idx[n // 2:]

    # First fold: initial marginal half-widths.
    residuals = np.abs(Ycal[first] - pred_cal[first])

    raw_b = np.array([
        qhat(residuals[:, j], 1 - alpha)
        for j in range(d)
    ])

    if not np.isfinite(raw_b).all():
        raise ValueError(
            "First CHR fold is too small for finite initial widths."
        )

    # Positive scales, determined without using the final fold.
    b = np.maximum(raw_b, eps)

    # Second fold: calibrate the maximum normalized residual.
    scores = np.max(
        np.abs(Ycal[final] - pred_cal[final]) / b,
        axis=1,
    )

    multiplier = qhat(scores, 1 - alpha)

    halfwidth = multiplier * b
    adjustments = (multiplier - 1.0) * b

    timer.switch("test")
    lower = pred_test - halfwidth
    upper = pred_test + halfwidth

    inside = (Ytest >= lower) & (Ytest <= upper)
    covered = inside.all(axis=1)
    marginal = inside.mean(axis=0)

    volumes = np.prod(
        np.maximum(upper - lower, 0.0),
        axis=1,
    )

    result = {
        "selected_partition": tuple((j,) for j in range(d)),
        "q_final": halfwidth,
        "base_halfwidth": b,
        "base_halfwidth_raw": raw_b,
        "floor_used": raw_b < eps,
        "multiplier": multiplier,
        "adjustment_ref": float(adjustments[reference_dim]),
        "adjustments": adjustments,
        "coverage": covered.mean(),
        "covered": covered,
        "coverages_per_dim": marginal,
        "balance": np.max(np.abs(marginal - marginal.mean())),
        "mean_volume": volumes.mean(),
        "median_volume": float(np.median(volumes)),
        "test_volume": volumes,
        "lower_bounds": lower,
        "upper_bounds": upper,
        "method": "CHR-residuals",
        "alpha": alpha,
    }
    return timer.finish(result)
