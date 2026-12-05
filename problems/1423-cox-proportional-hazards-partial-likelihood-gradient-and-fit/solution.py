import numpy as np


def neg_log_partial_likelihood(beta, X, times, events):
    beta = np.asarray(beta, dtype=float)
    X = np.asarray(X, dtype=float)
    times = np.asarray(times)
    events = np.asarray(events, dtype=bool)

    eta = X @ beta
    total = 0.0

    for i in np.where(events)[0]:
        risk = times >= times[i]
        risk_eta = eta[risk]
        m = np.max(risk_eta)

        log_risk_sum = m + np.log(np.sum(np.exp(risk_eta - m)))
        total += eta[i] - log_risk_sum

    return float(-total)


def gradient(beta, X, times, events):
    beta = np.asarray(beta, dtype=float)
    X = np.asarray(X, dtype=float)
    times = np.asarray(times)
    events = np.asarray(events, dtype=bool)

    eta = X @ beta
    grad = np.zeros(X.shape[1], dtype=float)

    for i in np.where(events)[0]:
        risk = times >= times[i]
        risk_eta = eta[risk]

        m = np.max(risk_eta)
        weights = np.exp(risk_eta - m)
        weights /= np.sum(weights)

        weighted_mean = np.sum(
            X[risk] * weights[:, None],
            axis=0
        )

        grad += weighted_mean - X[i]

    return grad


def fit_cox(X, times, events, lr=0.1, n_iter=500):
    X = np.asarray(X, dtype=float)
    beta = np.zeros(X.shape[1], dtype=float)

    for _ in range(n_iter):
        beta -= lr * gradient(beta, X, times, events)

    return beta


def hazard_ratio(beta):
    return np.exp(beta)