# --- cell 1 ---
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def train(X_train, y_train, X_val, y_val):

    best_model = None
    best_acc = -1

    # Try different regularization strengths
    for C in [0.1, 1, 10, 100]:

        model = SVC(
            kernel='rbf',
            C=C,
            gamma='scale'
        )

        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        if acc > best_acc:
            best_acc = acc
            best_model = model

    def predict(X):
        return best_model.predict(X).astype(int)

    return predict