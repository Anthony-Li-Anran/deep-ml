import numpy as np

def condition_gaussian(mu, Sigma, idx_obs, y_obs):
    # return (mu_m, Sigma_m, mu_p, Sigma_p) over hidden coordinates in increasing index order
    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    idx_obs = np.asarray(idx_obs, dtype=int)
    y_obs = np.asarray(y_obs, dtype=float)

    n = len(mu)
    idx_hidden = np.setdiff1d(np.arange(n), idx_obs)

    mu1 = mu[idx_hidden]
    mu2 = mu[idx_obs]

    S11 = Sigma[np.ix_(idx_hidden, idx_hidden)]
    S12 = Sigma[np.ix_(idx_hidden, idx_obs)]
    S21 = Sigma[np.ix_(idx_obs, idx_hidden)]
    S22 = Sigma[np.ix_(idx_obs, idx_obs)]

    # Moment form
    delta = y_obs - mu2
    mu_m = mu1 + S12 @ np.linalg.solve(S22, delta)
    Sigma_m = S11 - S12 @ np.linalg.solve(S22, S21)

    # Precision form
    Lambda = np.linalg.solve(Sigma, np.eye(n))
    L11 = Lambda[np.ix_(idx_hidden, idx_hidden)]
    L12 = Lambda[np.ix_(idx_hidden, idx_obs)]

    mu_p = mu1 - np.linalg.solve(L11, L12 @ delta)
    Sigma_p = np.linalg.solve(L11, np.eye(len(idx_hidden)))

    return (
        np.asarray(mu_m, dtype=float),
        np.asarray(Sigma_m, dtype=float),
        np.asarray(mu_p, dtype=float),
        np.asarray(Sigma_p, dtype=float)
    )
