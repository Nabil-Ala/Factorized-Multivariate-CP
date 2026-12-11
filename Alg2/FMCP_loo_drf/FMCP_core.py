"""Simple global FMCP selection (LOO) and random-partition baseline."""

import numpy as np
import pandas as pd
from utils import JCS, _df
from cp_timing import PhaseTimer


def _prepare(Xcal, Ycal, Xtest, Ytest, Partitions, alpha, method):
    if not 0 < alpha < 1 or method not in ("Bonferroni", "Max-Agg", "Max-Rank"):
        raise ValueError("Invalid alpha or method.")
    if Partitions is None:
        raise ValueError("Please provide Partitions.")

    Xcal, Ycal, Xtest, Ytest = map(_df, (Xcal, Ycal, Xtest, Ytest))
    parts = [tuple(tuple(g) for g in P) for P in Partitions]
    d = Ycal.shape[1]
    if not parts or any(not P or any(not g for g in P) or
                        sorted(i for g in P for i in g) != list(range(d)) for P in parts):
        raise ValueError("Each partition must contain every output coordinate exactly once.")
    if len(Xcal) != len(Ycal) or len(Xtest) != len(Ytest) or not len(Xcal) or not len(Xtest):
        raise ValueError("X/Y row counts must match, and datasets must be nonempty.")
    if Ytest.shape[1] != d:
        raise ValueError("Ycal and Ytest must have the same output dimension.")
    return Xcal, Ycal, Xtest, Ytest, parts


def _scores(X, Y, P, model, sub_score):
    return np.column_stack([sub_score(X, Y, g, model) for g in P])


def _volume(volume, X, group, q):
    v = np.asarray(volume(X, group, q), dtype=float).reshape(-1)
    if v.size not in (1, len(X)):
        raise ValueError("volume must return one value per row or a scalar.")
    return np.broadcast_to(v, (len(X),))


def _loo_quantiles(S, alpha, method):
    """One leave-one-out threshold vector per selection observation."""
    n, m = S.shape
    if method == "Max-Rank":
        # Direct but slower: use the original JCS on each leave-one-out sample.
        return np.array([
            np.broadcast_to(JCS(np.delete(S, i, axis=0), alpha=alpha, method=method), (m,))
            for i in range(n)
        ])

    T = S if method == "Bonferroni" else S.max(axis=1, keepdims=True)
    level = 1 - alpha / m if method == "Bonferroni" else 1 - alpha
    k = min(max(int(np.ceil(n * level)), 1), n - 1)
    ordered = np.sort(T, axis=0)
    q = np.where(T <= ordered[k - 1], ordered[k], ordered[k - 1])
    return q if method == "Bonferroni" else np.repeat(q, m, axis=1)


def _evaluate(Xcal, Ycal, Xtest, Ytest, model, sub_score, volume, P, alpha, method,
              timer=None):
    q = JCS(_scores(Xcal, Ycal, P, model, sub_score), alpha=alpha, method=method)
    if timer is not None:
        timer.switch("test")
    group_covered = _scores(Xtest, Ytest, P, model, sub_score) <= q
    covered = group_covered.all(axis=1)
    rates = group_covered.mean(axis=0)

    test_volume = np.ones(len(Xtest))
    for g, qg in zip(P, np.broadcast_to(q, (len(P),))):
        test_volume *= _volume(volume, Xtest, g, qg)

    return {
        "selected_partition": P, "q_final": q,
        "coverage": covered.mean(), "covered": covered,
        "mean_volume": test_volume.mean(),
        "median_volume": float(np.median(test_volume)),
        "test_volume": test_volume, "balance": np.max(np.abs(rates - rates.mean())),
        "sub-score": sub_score, "volume": volume, "method": method, "alpha": alpha,
    }


def FMCP_expected_volume_select(Xcal, Ycal, Xtest, Ytest, model, sub_score,
                                volume, alpha=0.10, Partitions=None, seed=0,
                                method="Bonferroni"):
    """Choose the partition with lowest mean LOO volume; recalibrate on a fresh fold."""
    timer = PhaseTimer()
    Xcal, Ycal, Xtest, Ytest, parts = _prepare(
        Xcal, Ycal, Xtest, Ytest, Partitions, alpha, method)
    sel, cal = np.array_split(np.random.default_rng(seed).permutation(len(Xcal)), 2)
    if len(sel) < 2 or not len(cal):
        raise ValueError("Need at least three calibration observations.")
    Xs, Ys = Xcal.iloc[sel], Ycal.iloc[sel]

    groups = {g for P in parts for g in P}
    group_scores = {g: np.asarray(sub_score(Xs, Ys, g, model)).reshape(-1)
                    for g in groups}

    loo_volumes = np.empty((len(sel), len(parts)))
    loo_q_candidates, q_candidates = {}, {}
    for p, P in enumerate(parts):
        S = np.column_stack([group_scores[g] for g in P])
        q_loo = _loo_quantiles(S, alpha, method)
        loo_q_candidates[P] = q_loo
        q_candidates[P] = JCS(S, alpha=alpha, method=method)

        v = np.ones(len(sel))
        for j, g in enumerate(P):
            vg = np.empty(len(sel))
            for q in np.unique(q_loo[:, j]):
                mask = q_loo[:, j] == q
                vg[mask] = _volume(volume, Xs, g, q)[mask]
            v *= vg
        loo_volumes[:, p] = v

    risk_table = pd.DataFrame({"partition": parts, "risk_hat": loo_volumes.mean(axis=0)})
    risk_table = risk_table.sort_values("risk_hat").reset_index(drop=True)
    chosen = risk_table.loc[0, "partition"]
    result = _evaluate(Xcal.iloc[cal], Ycal.iloc[cal], Xtest, Ytest,
                       model, sub_score, volume, chosen, alpha, method, timer=timer)
    result.update(risk_table=risk_table, q_candidates=q_candidates,
                  loo_q_candidates=loo_q_candidates, loo_volumes=loo_volumes,
                  partitions=parts, selection_indices=sel, calibration_indices=cal,
                  selection_strategy="loo")
    return timer.finish(result)


FMCP_global_LOO = FMCP_expected_volume_select


def FMCP_random_partition(Xcal, Ycal, Xtest, Ytest, model, sub_score,
                          volume, alpha=0.10, Partitions=None, seed=0,
                          method="Bonferroni"):
    """Choose a random partition and calibrate it on all calibration observations."""
    timer = PhaseTimer()
    Xcal, Ycal, Xtest, Ytest, parts = _prepare(
        Xcal, Ycal, Xtest, Ytest, Partitions, alpha, method)
    P = parts[np.random.default_rng(seed).integers(len(parts))]
    result = _evaluate(Xcal, Ycal, Xtest, Ytest,
                       model, sub_score, volume, P, alpha, method, timer=timer)
    result.update(risk_table=pd.DataFrame(columns=["partition", "risk_hat"]),
                  q_candidates={}, selection_indices=np.empty(0, dtype=int),
                  calibration_indices=np.arange(len(Xcal)), selection_strategy="random")
    return timer.finish(result)
