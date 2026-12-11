from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import pandas as pd
from tqdm import tqdm

import config as cfg
from data_processing import load_real_data, split_data
from exp_runner import (
    experiment_id, fit_model, run_cp_method,
    make_result_row, _model_failure_rows,
)
from utils import generate_partitions


def sampling_seed(seed, method):
    code = zlib.crc32(method.encode("utf-8"))
    return int(np.random.SeedSequence([int(seed), code]).generate_state(1)[0])


def add_timing(row, fit):
    for key in ("calibration_time", "test_time", "total_time"):
        row[key] = float(fit.get(key, np.nan))

    row.update(
        time=row["total_time"],
        timing_mode="standalone",
        sampling_seed=sampling_seed(row["seed"], row["method"]),
    )
    return row


def run_one_seed(group, name, sizes, X, Y, partitions, seed):
    start = perf_counter()
    X, Y = X[:3000], Y[:3000]
    X_train, X_cal, Y_train, Y_cal, X_test, Y_test = split_data(X, Y, seed)
    split_time = perf_counter() - start

    max_abs_y = float(max(np.abs(Y_cal).max(), np.abs(Y_test).max()))
    model, model_info, tuning = fit_model(X_train, Y_train, seed)

    for row in tuning:
        row.update(
            group=group, name=name,
            experiment=experiment_id(group, name, sizes),
            group_sizes="-".join(map(str, sizes)),
            seed=int(seed),
            model_name=model_info["model_name"],
        )

    rows = []

    for alpha in cfg.ALPHAS:
        for method in cfg.METHODS:
            print(f"    {method}, alpha={alpha}")

            model.clear_cache()
            model.rng = np.random.default_rng(sampling_seed(seed, method))

            try:
                fit = run_cp_method(
                    method, X_cal, Y_cal, X_test, Y_test,
                    model, partitions, alpha, seed,
                )
                error = None
            except Exception as exc:
                fit, error = {}, repr(exc)

            row = make_result_row(
                group, name, sizes, seed, alpha, method,
                method_time=fit.get("total_time", np.nan),
                model_info=model_info,
                split_time=split_time,
                max_abs_y=max_abs_y,
                fit=fit,
                error=error,
            )

            row.update(
                n_train=len(X_train),
                n_cal=len(X_cal),
                n_test=len(X_test),
            )
            rows.append(add_timing(row, fit))
            del fit

    return rows, tuning


def run_one_experiment(group, name, sizes, seeds=None, results_dir=None):
    seeds = cfg.SEEDS if seeds is None else list(seeds)
    folder = Path(results_dir) if results_dir is not None else Path(cfg.RESULTS_DIR) / "timing"
    folder.mkdir(parents=True, exist_ok=True)

    exp_id = experiment_id(group, name, sizes)
    out_results = folder / f"{exp_id}_results.csv"
    out_tuning = folder / f"{exp_id}_tuning.csv"

    print(f"\n=== {exp_id} (standalone timing) ===")

    X, Y = load_real_data(cfg.DATA_DIR, group, name)
    X, Y = X[:cfg.N_MAX], Y[:cfg.N_MAX]

    if sum(sizes) != Y.shape[1]:
        raise ValueError(f"group_sizes={sizes} do not sum to d={Y.shape[1]} for {group}/{name}")

    partitions = generate_partitions(d=Y.shape[1], group_sizes=sizes)
    rows, tuning_rows = [], []

    for seed in tqdm(seeds):
        print(f"  seed={seed}")

        try:
            results, tuning = run_one_seed(
                group, name, sizes, X, Y, partitions, seed
            )
            rows.extend(results)
            tuning_rows.extend(tuning)

        except Exception as exc:
            print(f"    failed: {exc}")
            rows.extend(
                add_timing(row, {})
                for row in _model_failure_rows(group, name, sizes, seed, repr(exc))
            )

        pd.DataFrame(rows).to_csv(out_results, index=False)

        if tuning_rows:
            pd.DataFrame(tuning_rows).to_csv(out_tuning, index=False)

    print(f"Saved {out_results}")

    if tuning_rows:
        print(f"Saved {out_tuning}")

    return pd.DataFrame(rows), pd.DataFrame(tuning_rows)


def run_all(experiments=None, seeds=None, results_dir=None):
    experiments = cfg.EXPERIMENTS if experiments is None else experiments
    seeds = None if seeds is None else list(seeds)

    return {
        experiment_id(group, name, sizes): run_one_experiment(
            group, name, sizes, seeds, results_dir
        )
        for group, name, sizes in experiments
    }


if __name__ == "__main__":
    run_all()