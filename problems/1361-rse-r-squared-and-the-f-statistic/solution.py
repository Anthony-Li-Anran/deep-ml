import numpy as np


def model_fit_stats(X: np.ndarray, y: np.ndarray) -> tuple:
    """Residual standard error, R-squared and the overall F-statistic.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (rse, r2, f_stat) as floats. RSS == 0 gives (0.0, 1.0, inf).
    """
    # Your code here
    n, p = X.shape

    D = np.column_stack([np.ones(n), X])
    beta = np.linalg.lstsq(D, y, rcond=None)[0]

    residuals = y - D @ beta
    RSS = np.sum(residuals ** 2)

    if np.isclose(RSS, 0, atol=1e-12):
        return 0.0, 1.0, float('inf')

    TSS = np.sum((y - np.mean(y)) ** 2)

    rse = np.sqrt(RSS / (n - p - 1))
    r2 = 1 - RSS / TSS

    f_stat = ((TSS - RSS) / p) / (RSS / (n - p - 1))

    return float(rse), float(r2), float(f_stat)

