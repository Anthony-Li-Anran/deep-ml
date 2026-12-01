import math

import numpy as np


def ols_inference(X: np.ndarray, y: np.ndarray) -> tuple:
    """Least-squares fit with an intercept, plus inference on each coefficient.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (coef, se, t, p), each a length-(p+1) array, intercept first.
    """
    # Your code here
    D = np.column_stack([np.ones(len(X)), X])
    n, p = X.shape

    beta = np.linalg.lstsq(D, y, rcond=None)[0]
    coef = beta

    RSS = np.sum((D @ beta - y) ** 2)
    sigma2 = RSS / (n - p - 1)

    variance = sigma2 * np.linalg.inv(D.T @ D)

    se = np.sqrt(np.diag(variance))

    t = coef / se

    p = np.array([
            math.erfc(abs(value) / math.sqrt(2))
            for value in t
        ])

    return coef, se, t, p




