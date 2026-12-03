import numpy as np


def bonferroni(pvals, alpha):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)

    adjusted = np.minimum(1, m * pvals)
    reject = pvals <= alpha / m

    return adjusted, reject


def holm(pvals, alpha):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)

    order = np.argsort(pvals)
    sorted_p = pvals[order]

    adjusted_sorted = np.minimum(
        1, np.maximum.accumulate(np.arange(m, 0, -1) * sorted_p)
    )

    adjusted = np.empty_like(pvals)
    adjusted[order] = adjusted_sorted

    return adjusted, adjusted <= alpha


def benjamini_hochberg(pvals, q):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)

    order = np.argsort(pvals)
    sorted_p = pvals[order]

    adjusted_sorted = m * sorted_p / np.arange(1, m + 1)
    adjusted_sorted = np.minimum(
        1, np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    )

    adjusted = np.empty_like(pvals)
    adjusted[order] = adjusted_sorted

    return adjusted, adjusted <= q