import numpy as np

class NaiveBayes():
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing

    def forward(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.classes = np.unique(y)
        self.priors = []
        self.probs = []

        for c in self.classes:
            X_c = X[y == c]

            # Prior probability
            self.priors.append(len(X_c) / len(X))

            # Conditional probability with smoothing
            prob = (X_c.sum(axis=0) + self.smoothing) / (
                len(X_c) + 2 * self.smoothing
            )

            self.probs.append(prob)

        self.priors = np.array(self.priors)
        self.probs = np.array(self.probs)

    def predict(self, X):
        X = np.asarray(X)
        scores = []

        for prior, prob in zip(self.priors, self.probs):
            score = np.log(prior) + np.sum(
                X * np.log(prob) +
                (1 - X) * np.log(1 - prob),
                axis=1
            )

            scores.append(score)

        return self.classes[np.argmax(scores, axis=0)]