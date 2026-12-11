from pathlib import Path
import json
import os
import time
from tqdm import tqdm
from drf_model import make_drf_model

if not os.environ.get("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)

import numpy as np
import pandas as pd

import config as cfg
from CP_flexible_methods import (
    DR_CP,
    PCP,
    MAHA_full,
    mahalanobis_sub_score,
    make_mahalanobis_volume,
)
from CP_hyperr_methods import CHR_residuals, M_CP, max_rank
from FMCP_core import FMCP_expected_volume_select, FMCP_random_partition
from data_processing import load_real_data, split_data
from utils import generate_partitions
from cp_runtime import CachedDRF


def experiment_id(group, name, group_sizes):
    return f"{group}_{name}_g{'-'.join(str(s) for s in group_sizes)}"


def fit_model(X_train, Y_train, seed, model_name=None):
    model_name = model_name or cfg.MODEL_NAME
    t0 = time.time()

    model = make_drf_model(seed=seed, **cfg.DRF_CONFIG)
    model.fit(X_train, Y_train)
    fit_time = time.time() - t0
    model = CachedDRF(model)

    tuning = model.tuning_table_.copy()
    tuning["selected"] = tuning["sigma"].eq(model.sigma)
    selected = tuning.loc[tuning["selected"]].iloc[0]

    info = {
        "model_name": "drf",
        "sigma": float(model.sigma),
        "tuning_val_nll": float(selected["val_nll"]),
        "model_fit_time": fit_time,
    }
    return model, info, tuning.to_dict("records")

    

def run_cp_method(method, X_cal, Y_cal, X_test, Y_test, model, partitions, alpha, seed):
    if method in ("FMCP-Hyperrectangle", "FMCP-Ellipsoid"):
        d = Y_cal.shape[1]
        partition = (
            tuple((j,) for j in range(d))
            if method == "FMCP-Hyperrectangle"
            else (tuple(range(d)),)
        )
        fit = FMCP_random_partition(
            Xcal=X_cal, Ycal=Y_cal,
            Xtest=X_test, Ytest=Y_test,
            model=model,
            sub_score=getattr(model, "fmcp_score", mahalanobis_sub_score),
            volume=getattr(model, "fmcp_volume", make_mahalanobis_volume(model)),
            alpha=alpha,
            Partitions=[partition],
            seed=seed,
            method="Bonferroni",
        )
        fit["selection_strategy"] = "fixed"
        return fit

    if method.startswith("FMCP-"):
        random_partition = method.startswith("FMCP-Random-")
        fmcp = FMCP_random_partition if random_partition else FMCP_expected_volume_select
        prefix = "FMCP-Random-" if random_partition else "FMCP-"
        return fmcp(
            Xcal=X_cal,
            Ycal=Y_cal,
            Xtest=X_test,
            Ytest=Y_test,
            model=model,
            sub_score=getattr(model, "fmcp_score", mahalanobis_sub_score),
            volume=getattr(model, "fmcp_volume", make_mahalanobis_volume(model)),
            alpha=alpha,
            Partitions=partitions,
            seed=seed,
            method=method.removeprefix(prefix),
        )

    if method == "Max-rank":
        return max_rank(X_cal, Y_cal, X_test, Y_test, model, alpha=alpha)

    if method == "M_CP":
        return M_CP(
            X_cal,
            Y_cal,
            X_test,
            Y_test,
            model=model,
            alpha=alpha,
            method="Max-Agg",
            n_samples=cfg.MCP_SAMPLES,
            seed=seed,
        )

    if method == "CHR-residuals":
        return CHR_residuals(X_cal, Y_cal, X_test, Y_test, model, alpha=alpha, seed=seed)

    if method == "MAHA_full":
        return MAHA_full(X_cal, Y_cal, X_test, Y_test, model, alpha=alpha)

    if method == "DRCP":
        return DR_CP(
            X_cal,
            Y_cal,
            X_test,
            Y_test,
            model,
            alpha=alpha,
            n_volume_samples=cfg.DRCP_VOLUME_SAMPLES,
            batch_size=cfg.BATCH_SIZE,
        )

    if method == "PCP":
        return PCP(
            X_cal,
            Y_cal,
            X_test,
            Y_test,
            model,
            alpha=alpha,
            n_pcp_samples=cfg.PCP_SAMPLES,
            n_volume_samples=cfg.DRCP_VOLUME_SAMPLES,
            batch_size=cfg.BATCH_SIZE,
        )

    raise ValueError(f"Unknown method: {method}")


def summarize_fit(fit):
    volume = np.asarray(fit.get("test_volume", []), dtype=float)
    return {
        "coverage": _to_float(fit.get("coverage")),
        "mean_volume": _to_float(np.nanmean(volume)) if volume.size else np.nan,
        "median_volume": _to_float(np.nanmedian(volume)) if volume.size else np.nan,
        "balance": _to_float(fit.get("balance", 0.0)),
        "selected_partition": json.dumps(fit.get("selected_partition", ""), default=str),
        "selection_strategy": fit.get("selection_strategy", ""),
    }


def make_result_row(
    group,
    name,
    group_sizes,
    seed,
    alpha,
    method,
    method_time,
    model_info,
    split_time,
    max_abs_y,
    fit=None,
    error=None,
):
    fit = fit or {}
    row = {
        "group": group,
        "name": name,
        "experiment": experiment_id(group, name, group_sizes),
        "group_sizes": "-".join(str(s) for s in group_sizes),
        "seed": int(seed),
        "alpha": float(alpha),
        "model_name": model_info.get("model_name", cfg.MODEL_NAME),
        "method": method,
        "time": float(method_time),
        "split_time": float(split_time),
        "model_fit_time": _to_float(model_info.get("model_fit_time")),
        "max_abs_y_cal_test": float(max_abs_y),
        "error": error,
        "sigma": _to_float(model_info.get("sigma")),
        "n_components": _to_float(model_info.get("n_components")),
        "reg_covar": _to_float(model_info.get("reg_covar")),
        "covariance_type": model_info.get("covariance_type", ""),
        "tuning_val_nll": _to_float(model_info.get("tuning_val_nll")),
    }
    row.update(summarize_fit(fit))
    return row


def run_one_seed(group, name, group_sizes, X_all, Y_all, partitions, seed):
    seed_rows = []
    tuning_rows = []

    t0 = time.time()
    X_train, X_cal, Y_train, Y_cal, X_test, Y_test = split_data(X_all, Y_all, seed)
    split_time = time.time() - t0
    max_abs_y = float(max(np.abs(Y_cal).max(), np.abs(Y_test).max()))

    model, model_info, model_tuning_rows = fit_model(X_train, Y_train, seed)
    for row in model_tuning_rows:
        row = dict(row)
        row.update({
            "group": group,
            "name": name,
            "experiment": experiment_id(group, name, group_sizes),
            "group_sizes": "-".join(str(s) for s in group_sizes),
            "seed": int(seed),
            "model_name": model_info["model_name"],
        })
        tuning_rows.append(row)

    for alpha in cfg.ALPHAS:
        for method in cfg.METHODS:
            print(f"    {method}, alpha={alpha}")
            t1 = time.time()
            try:
                fit = run_cp_method(method, X_cal, Y_cal, X_test, Y_test, model, partitions, alpha, seed)
                fit["alpha"] = alpha
                error = None
            except Exception as e:
                fit = {}
                error = repr(e)

            method_time = time.time() - t1
            seed_rows.append(
                make_result_row(
                    group,
                    name,
                    group_sizes,
                    seed,
                    alpha,
                    method,
                    method_time,
                    model_info,
                    split_time,
                    max_abs_y,
                    fit=fit,
                    error=error,
                )
            )

    return seed_rows, tuning_rows


def run_one_experiment(group, name, group_sizes, seeds=None, results_dir=None):
    seeds = cfg.SEEDS if seeds is None else list(seeds)
    results_dir = Path(cfg.RESULTS_DIR if results_dir is None else results_dir)
    results_dir.mkdir(exist_ok=True)

    exp_id = experiment_id(group, name, group_sizes)
    out_results = results_dir / f"{exp_id}_results.csv"
    out_tuning = results_dir / f"{exp_id}_tuning.csv"

    print(f"\n=== {exp_id} ===")
    X_all, Y_all = load_real_data(cfg.DATA_DIR, group, name)
    X_all, Y_all = X_all[: cfg.N_MAX], Y_all[: cfg.N_MAX]

    if sum(group_sizes) != Y_all.shape[1]:
        raise ValueError(f"group_sizes={group_sizes} do not sum to d={Y_all.shape[1]} for {group}/{name}")

    partitions = generate_partitions(d=Y_all.shape[1], group_sizes=group_sizes)
    rows = []
    tuning_rows = []

    for seed in tqdm(seeds):
        print(f"  seed={seed}")
        try:
            seed_rows, seed_tuning_rows = run_one_seed(
                group,
                name,
                group_sizes,
                X_all,
                Y_all,
                partitions,
                seed,
            )
            rows.extend(seed_rows)
            tuning_rows.extend(seed_tuning_rows)
        except Exception as e:
            print(f"    failed: {e}")
            rows.extend(_model_failure_rows(group, name, group_sizes, seed, repr(e)))

        pd.DataFrame(rows).to_csv(out_results, index=False)
        if tuning_rows:
            pd.DataFrame(tuning_rows).to_csv(out_tuning, index=False)

    print(f"Saved {out_results}")
    if tuning_rows:
        print(f"Saved {out_tuning}")

    return pd.DataFrame(rows), pd.DataFrame(tuning_rows)


def run_all(experiments=None, seeds=None, results_dir=None):
    experiments = cfg.EXPERIMENTS if experiments is None else experiments
    outputs = {}

    for group, name, group_sizes in experiments:
        outputs[experiment_id(group, name, group_sizes)] = run_one_experiment(
            group,
            name,
            group_sizes,
            seeds=seeds,
            results_dir=results_dir,
        )

    return outputs


def _model_failure_rows(group, name, group_sizes, seed, error):
    model_info = {"model_name": cfg.MODEL_NAME}
    rows = []
    for alpha in cfg.ALPHAS:
        for method in cfg.METHODS:
            rows.append(
                make_result_row(
                    group,
                    name,
                    group_sizes,
                    seed,
                    alpha,
                    method,
                    method_time=np.nan,
                    model_info=model_info,
                    split_time=np.nan,
                    max_abs_y=np.nan,
                    fit={},
                    error=f"model failed: {error}",
                )
            )
    return rows


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


if __name__ == "__main__":
    run_all()
