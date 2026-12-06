import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    # Your code here
    n, d = X.shape

    # 1. Add bias column
    X_d = np.concatenate([np.ones((n, 1)), X], axis=1)

    # 2. Initialize parameters
    theta = np.zeros(d + 1)

    losses = []

    for _ in range(iterations):

        # 3. Prediction
        y_hat = sigmoid(X_d @ theta)

        # 4. Calculate BCE loss (SUM)
        loss = -np.sum(
            y * np.log(y_hat) +
            (1 - y) * np.log(1 - y_hat)
        )
        losses.append(round(float(loss), 4))

        # 5. Calculate gradient (SUM)
        gradient = X_d.T @ (y_hat - y)

        # 6. Update parameters
        theta -= learning_rate * gradient

    coefficients = np.round(theta, 4).tolist()

    return coefficients, losses

