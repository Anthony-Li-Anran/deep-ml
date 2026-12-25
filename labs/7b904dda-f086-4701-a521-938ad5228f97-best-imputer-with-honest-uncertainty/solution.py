# --- cell 1 ---
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    ExtraTreesRegressor
)
from sklearn.model_selection import train_test_split


def impute(X_missing):
    X = np.asarray(X_missing, dtype=np.float64)
    n, d = X.shape

    hidden = np.isnan(X)
    mean = X.copy()
    var = np.ones((n, d), dtype=np.float64)

    for j in range(d):
        miss = hidden[:, j]

        if not np.any(miss):
            continue

        # Observed samples for the target column
        obs = ~miss
        rows = np.where(obs)[0]
        y = X[obs, j]

        # Other columns as predictors
        cols = np.array([k for k in range(d) if k != j])

        if len(rows) < 50:
            mean[miss, j] = np.nanmean(y)
            var[miss, j] = max(np.nanvar(y), 1e-4)
            continue

        A = X[:, cols]

        # ExtraTrees: replace missing values and add missing indicators
        A_et = np.concatenate([
            np.where(np.isnan(A), 0.0, A),
            np.isnan(A).astype(float)
        ], axis=1)

        # Validation split for honest variance estimation
        tr, va = train_test_split(
            np.arange(len(rows)),
            test_size=0.2,
            random_state=42
        )

        # Model 1: gradient boosting (native NaN support)
        def make_hgb():
            return HistGradientBoostingRegressor(
                max_iter=150,
                max_leaf_nodes=15,
                learning_rate=0.06,
                min_samples_leaf=20,
                l2_regularization=2.0,
                random_state=42
            )

        # Model 2: extremely randomized trees
        def make_et():
            return ExtraTreesRegressor(
                n_estimators=80,
                max_features=0.9,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42
            )

        # Validation predictions
        hgb = make_hgb()
        et = make_et()

        hgb.fit(A[rows[tr]], y[tr])
        et.fit(A_et[rows[tr]], y[tr])

        pred_h = hgb.predict(A[rows[va]])
        pred_e = et.predict(A_et[rows[va]])

        pred_val = 0.5 * pred_h + 0.5 * pred_e

        # Empirical predictive variance
        residual = y[va] - pred_val
        v = max(float(np.mean(residual ** 2)) * 1.05, 1e-4)

        # Refit on all available observations
        hgb.fit(A[obs], y)
        et.fit(A_et[obs], y)

        # Predict missing entries
        pred_h = hgb.predict(A[miss])
        pred_e = et.predict(A_et[miss])

        pred = 0.5 * pred_h + 0.5 * pred_e

        mean[miss, j] = pred
        var[miss, j] = v

    return mean, var