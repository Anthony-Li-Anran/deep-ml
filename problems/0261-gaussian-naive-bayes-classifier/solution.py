import numpy as np

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.
    
    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)
    
    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    # Your code here

    classes = np.unique(y_train)
    scores = []

    for c in classes:
        X_c = X_train[y_train == c]

        # Prior probability
        prior = len(X_c) / len(X_train)

        # Mean and variance for each feature
        mean = np.mean(X_c, axis=0)
        var = np.var(X_c, axis=0) + 1e-9

        # Log Gaussian likelihood
        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * var)
            + (X_test - mean) ** 2 / var,
            axis=1
        )

        scores.append(np.log(prior) + log_likelihood)

    scores = np.array(scores)

    # Return class with highest posterior probability
    return classes[np.argmax(scores, axis=0)]