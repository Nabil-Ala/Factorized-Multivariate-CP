import numpy as np
import pandas as pd
import itertools


def qhat(scores, level):
    scores = np.sort(np.asarray(scores))
    n = len(scores)
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    return scores[k - 1]


def JCS(scores, alpha, method="Bonferroni"):

    scores = np.asarray(scores)

    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)

    n, m = scores.shape

    if method == "Bonferroni":
        return np.array([
            qhat(scores[:, j], 1 - alpha / m)
            for j in range(m)
        ])

    if method == "Max-Agg":
        scores_max = np.max(scores, axis=1)
        return qhat(scores_max, 1 - alpha)

    if method == "Max-Rank":
        ranks = np.argsort(np.argsort(scores, axis=0), axis=0) + 1
        ranks_max = np.max(ranks, axis=1)
        R_hat = int(qhat(ranks_max, 1 - alpha))
        R_hat = min(max(R_hat, 1), n)
        q = np.sort(scores, axis=0)[R_hat - 1, :]
        return q

    raise ValueError("method must be 'Bonferroni', 'Max-Agg', or 'Max-Rank'.")


def generate_partitions(d, group_sizes):
    """
    Generate J(d1,...,dm): all partitions of {0,...,d-1}
    with group sizes group_sizes = (d1,...,dm).
    """
    if sum(group_sizes) != d:
        raise ValueError("sum(group_sizes) must equal d.")

    group_sizes = tuple(group_sizes)
    out = set()

    def rec(remaining, sizes):
        if not sizes:
            yield tuple()
            return

        size = sizes[0]

        for group in itertools.combinations(remaining, size):
            group = tuple(sorted(group))
            rest = tuple(j for j in remaining if j not in group)

            for tail in rec(rest, sizes[1:]):
                partition = tuple(sorted((group,) + tail))
                yield partition

    for partition in rec(tuple(range(d)), group_sizes):
        out.add(partition)

    return sorted(out)

def _arr(A):
    return A.to_numpy() if hasattr(A, "to_numpy") else np.asarray(A)

def _df(A):
    return A.reset_index(drop=True) if hasattr(A, "reset_index") else pd.DataFrame(A)
