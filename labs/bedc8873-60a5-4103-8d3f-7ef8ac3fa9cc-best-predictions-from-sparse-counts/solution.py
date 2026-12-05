# --- cell 1 ---
import numpy as np
from scipy.special import betaln, logsumexp
from scipy.optimize import minimize


def fit_predict(successes, trials, features):
    s = np.asarray(successes, dtype=np.float64)
    n = np.asarray(trials, dtype=np.float64)
    f = n - s
    X = np.asarray(features, dtype=np.float64)

    # 1. Feature preprocessing
    X = np.where(np.isfinite(X), X, 0.0)

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    X = np.clip((X - mean) / np.maximum(std, 1e-8), -5, 5)

    Z = np.column_stack([
        np.ones(len(X)),
        X,
        np.tanh(X),
        np.clip(X ** 2 - 1, -3, 5)
    ])

    # 2. Construct a flexible Beta mixture
    global_mean = np.clip(
        (s.sum() + 0.5) / (n.sum() + 1.0),
        0.005, 0.995
    )

    means = np.unique(np.concatenate([
        [0.015, 0.05, 0.15, 0.30, 0.50,
         0.70, 0.85, 0.95, 0.985],
        [global_mean]
    ]))

    concentrations = np.array([1.5, 8.0, 40.0])

    mu, kappa = np.meshgrid(means, concentrations)
    mu = mu.ravel()
    kappa = kappa.ravel()

    a = mu * kappa
    b = (1.0 - mu) * kappa

    K = len(a)
    D = Z.shape[1]

    # Groups with no observations provide no likelihood information
    mask = n > 0
    if not np.any(mask):
        return np.full(len(n), 0.5)

    Z_train = Z[mask]
    s_train = s[mask]
    f_train = f[mask]

    # 3. Component-wise marginal log likelihood
    evidence = (
        betaln(
            s_train[:, None] + a[None, :],
            f_train[:, None] + b[None, :]
        )
        - betaln(a, b)[None, :]
    )

    G = len(s_train)

    # 4. Regularized conditional mixture likelihood
    reg = 0.001

    penalty = np.ones((D, K))
    penalty[0, :] = 0.01

    def objective(params):
        W = params.reshape(D, K)

        logits = np.einsum(
            "nd,dk->nk", Z_train, W,
            optimize=False
        )

        log_prior = (
            logits - logsumexp(
                logits, axis=1, keepdims=True
            )
        )

        joint = log_prior + evidence

        log_marginal = logsumexp(
            joint, axis=1, keepdims=True
        )

        prior_weights = np.exp(log_prior)
        responsibilities = np.exp(joint - log_marginal)

        loss = (
            -log_marginal.mean()
            + 0.5 * reg * np.sum(penalty * W ** 2)
        )

        grad = np.einsum(
            "nd,nk->dk",
            Z_train,
            prior_weights - responsibilities,
            optimize=False
        ) / G

        grad += reg * penalty * W

        return loss, grad.ravel()

    # 5. Deterministic initialization and optimization
    W0 = np.zeros((D, K))

    W0[0] = -2.0 * (mu - global_mean) ** 2

    result = minimize(
        objective,
        W0.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": 80,
            "ftol": 1e-8,
            "gtol": 1e-5,
            "maxcor": 8
        }
    )

    W = result.x.reshape(D, K)

    if not np.all(np.isfinite(W)):
        W = W0

    # 6. Feature-dependent prior weights
    logits = np.einsum(
        "nd,dk->nk", Z, W,
        optimize=False
    )

    log_prior = (
        logits - logsumexp(
            logits, axis=1, keepdims=True
        )
    )

    # 7. Bayesian posterior update
    log_evidence = (
        betaln(
            s[:, None] + a[None, :],
            f[:, None] + b[None, :]
        )
        - betaln(a, b)[None, :]
    )

    log_post = log_prior + log_evidence

    post_weights = np.exp(
        log_post - logsumexp(
            log_post, axis=1, keepdims=True
        )
    )

    # 8. Posterior predictive probability
    component_predictions = (
        s[:, None] + a[None, :]
    ) / (
        n[:, None] + a[None, :] + b[None, :]
    )

    predictions = np.sum(
        post_weights * component_predictions,
        axis=1
    )

    # 9. Numerical safety
    fallback = (s + 1.0) / (n + 2.0)

    predictions = np.where(
        np.isfinite(predictions),
        predictions,
        fallback
    )

    return np.clip(predictions, 1e-6, 1 - 1e-6)