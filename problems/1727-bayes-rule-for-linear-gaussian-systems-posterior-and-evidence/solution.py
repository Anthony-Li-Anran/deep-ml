import numpy as np

def lgs_posterior(mu_z, Sigma_z, W, b, Sigma_y, y):
    # return (mu_post (L,), Sigma_post (L, L), log_evidence float)
    mu_z = np.asarray(mu_z, dtype=float)
    Sigma_z = np.asarray(Sigma_z, dtype=float)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    Sigma_y = np.asarray(Sigma_y, dtype=float)
    y = np.asarray(y, dtype=float)

    L = len(mu_z)

    # Compute prior and observation precision matrices using linear solves
    Sigma_z_inv = np.linalg.solve(Sigma_z, np.eye(L))
    Sigma_y_inv = np.linalg.solve(Sigma_y, np.eye(len(y)))

    # Posterior covariance
    precision_post = Sigma_z_inv + W.T @ Sigma_y_inv @ W
    Sigma_post = np.linalg.solve(precision_post, np.eye(L))

    # Posterior mean
    rhs = W.T @ Sigma_y_inv @ (y - b) + Sigma_z_inv @ mu_z
    mu_post = np.linalg.solve(precision_post, rhs)

    # Evidence: p(y) = N(y | W mu_z + b, Sigma_y + W Sigma_z W.T)
    mu_y = W @ mu_z + b
    Sigma_evidence = Sigma_y + W @ Sigma_z @ W.T
    residual = y - mu_y

    # Stable log determinant and Mahalanobis distance
    sign, logdet = np.linalg.slogdet(Sigma_evidence)
    if sign <= 0:
        raise ValueError("Evidence covariance must be positive definite")

    solved_residual = np.linalg.solve(Sigma_evidence, residual)
    log_evidence = -0.5 * (
        len(y) * np.log(2.0 * np.pi)
        + logdet
        + residual @ solved_residual
    )

    return (
        np.asarray(mu_post, dtype=float),
        np.asarray(Sigma_post, dtype=float),
        float(log_evidence)
    )
