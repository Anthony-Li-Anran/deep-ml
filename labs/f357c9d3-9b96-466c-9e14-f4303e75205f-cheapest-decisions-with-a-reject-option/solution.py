# --- cell 1 ---
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier


NUMERIC = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]


def _log_features(X):
    X = np.asarray(X, dtype=float).copy()
    X[:, 3] = np.log1p(np.maximum(X[:, 3], 0))
    X[:, 4] = np.log1p(np.maximum(X[:, 4], 0))
    return X


def train(X_train, y_train):
    numeric_cols = [c for c in NUMERIC if c in X_train.columns]
    categorical_cols = [
        c for c in X_train.columns if c not in numeric_cols
    ]

    # Numeric preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_log_features))
    ])

    # Categorical preprocessing
    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", encoder)
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=20,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model


def decide(model, X, costs):
    p = model.predict_proba(X)[:, 1]

    c_fp = float(costs["c_fp"])
    c_fn = float(costs["c_fn"])
    c_reject = float(costs["c_reject"])

    # Expected cost of each action
    cost_0 = p * c_fn
    cost_1 = (1 - p) * c_fp
    cost_2 = np.full(len(p), c_reject)

    # Choose the action with minimum expected cost
    expected_costs = np.column_stack([
        cost_0,
        cost_1,
        cost_2
    ])

    return np.argmin(expected_costs, axis=1)