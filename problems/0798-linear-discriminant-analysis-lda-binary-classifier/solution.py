import numpy as np

def lda_predict(X_train, y_train, X_test):
    """
    Fit a binary LDA classifier on (X_train, y_train) and predict labels for X_test.

    Args:
        X_train: array-like of shape (n_samples, n_features)
        y_train: array-like of shape (n_samples,) with values in {0, 1}
        X_test:  array-like of shape (n_test, n_features)

    Returns:
        List[int] of predicted labels (0 or 1) for each row in X_test.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=float)

    # Separate two classes
    X0 = X_train[y_train == 0]
    X1 = X_train[y_train == 1]

    # Class means
    mu0 = np.mean(X0, axis=0)
    mu1 = np.mean(X1, axis=0)

    # Class priors
    pi0 = len(X0) / len(X_train)
    pi1 = len(X1) / len(X_train)

    # Shared covariance matrix
    centered0 = X0 - mu0
    centered1 = X1 - mu1

    cov = (
        centered0.T @ centered0 +
        centered1.T @ centered1
    ) / len(X_train)

    # Small regularization for numerical stability
    cov += 1e-8 * np.eye(cov.shape[0])

    # Linear discriminant coefficients
    w = np.linalg.solve(cov, mu1 - mu0)

    # Decision threshold
    threshold = (
        0.5 * (mu1 + mu0) @ w
        + np.log(pi0 / pi1)
    )

    # Predict
    predictions = (X_test @ w > threshold).astype(int)

    return predictions.tolist()