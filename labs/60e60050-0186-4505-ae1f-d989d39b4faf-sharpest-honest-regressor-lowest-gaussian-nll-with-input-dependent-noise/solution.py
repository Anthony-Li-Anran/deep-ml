# --- cell 1 ---
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def fit(X_train, y_train):
    """Marginal Gaussian: ignores the inputs entirely."""
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=float)

    n, d = X.shape

    # 1. Robust normalization
    x_med = np.median(X, axis=0)
    x_q25 = np.percentile(X, 25, axis=0)
    x_q75 = np.percentile(X, 75, axis=0)

    x_scale = (x_q75 - x_q25) / 1.349
    x_scale = np.where(x_scale > 1e-10, x_scale, 1.0)

    Xs = (X - x_med) / x_scale

    y_med = np.median(y)
    y_scale = (np.percentile(y, 75) - np.percentile(y, 25)) / 1.349

    if y_scale < 1e-10:
        y_scale = max(np.std(y), 1.0)

    ys = (y - y_med) / y_scale

    # 2. Robust mean model
    leaf = max(15, min(35, n // 40))

    def make_mean_model():
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.07,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=leaf,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=42
        )

    # 3. Out-of-fold predictions
    oof = np.zeros(n)

    kf = KFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    for train_idx, val_idx in kf.split(Xs):
        model = make_mean_model()

        model.fit(Xs[train_idx], ys[train_idx])

        oof[val_idx] = model.predict(Xs[val_idx])

    # 4. Fit final mean model on all data
    mean_model = make_mean_model()
    mean_model.fit(Xs, ys)

    # 5. Estimate input-dependent noise
    residual = ys - oof

    eps = 1e-6
    log_residual = np.log(np.abs(residual) + eps)

    noise_model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.06,
        max_iter=120,
        max_leaf_nodes=12,
        min_samples_leaf=max(20, min(45, n // 35)),
        l2_regularization=4.0,
        early_stopping=False,
        random_state=123
    )

    noise_model.fit(Xs, log_residual)

    return {
        "x_med": x_med,
        "x_scale": x_scale,
        "y_med": y_med,
        "y_scale": y_scale,
        "mean_model": mean_model,
        "noise_model": noise_model,
        "min_sigma": max(
            0.001 * (
                np.percentile(y, 75) - np.percentile(y, 25)
            ) / 1.349,
            1e-10 * y_scale
        )
    }


def predict(model, X):
    X = np.asarray(X, dtype=float)

    Xs = (
        X - model["x_med"]
    ) / model["x_scale"]

    # Predict mean
    mu = (
        model["mean_model"].predict(Xs)
        * model["y_scale"]
        + model["y_med"]
    )

    # Predict median absolute residual
    log_sigma = model["noise_model"].predict(Xs)

    # For Gaussian noise:
    # median(|Z|) = 0.67449
    sigma = (
        np.exp(np.clip(log_sigma, -15, 8))
        * model["y_scale"]
        / 0.67448975
    )

    # Enforce the minimum allowed standard deviation
    sigma = np.maximum(sigma, model["min_sigma"])

    return (
        np.asarray(mu, dtype=float),
        np.asarray(sigma, dtype=float)
    )