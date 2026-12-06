import numpy as np

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    # Your code here
    C = max(y) + 1

    n, d = X.shape

    theta = np.zeros((d + 1, C))

    X_d = np.concatenate([np.ones((n, 1)), X], axis=1)

    Y = np.eye(C)[y]

    losses = []

    for _ in range(iterations):

        # 4. Forward propagation
        z = X_d @ theta
        y_hat = softmax(z)

        # 5. Cross Entropy Loss (SUM)
        loss = -np.sum(Y * np.log(y_hat))
        losses.append(round(float(loss), 4))

        # 6. Gradient (SUM)
        gradient = X_d.T @ (y_hat - Y)

        # 7. Update parameters
        theta -= learning_rate * gradient

    # 8. Return coefficients in C x (d+1) format
    coefficients = np.round(theta.T, 4).tolist()

    return coefficients, losses
