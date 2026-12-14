"""Build the scikit-learn ColumnTransformer and end-to-end Pipeline."""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import BOOL_COLS, CATEGORICAL_COLS, NUMERIC_COLS


def _bool_to_int(X):
    """Convert boolean columns (True/False) to integers (1/0)."""
    return np.asarray(X, dtype=int)


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer that scales numerics, encodes dst_port, and casts booleans.

    Returns:
        Configured ColumnTransformer (unfitted).
    """
    bool_transformer = FunctionTransformer(_bool_to_int, feature_names_out="one-to-one")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
            ("bool", bool_transformer, BOOL_COLS),
        ],
        remainder="drop",
    )
    return preprocessor


def build_pipeline(model: BaseEstimator) -> Pipeline:
    """Wrap the preprocessor and a model into a single leak-free Pipeline.

    Args:
        model: Any scikit-learn compatible estimator (classifier or anomaly detector).

    Returns:
        A scikit-learn Pipeline with ('preprocessor', ...) and ('model', ...).
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


if __name__ == "__main__":
    # Quick sanity check: verify shapes, feature count, and zero NaNs after transform
    from src.data_loader import load_dataset, split_data

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    print(f"Train raw shape:         {X_train.shape}, anomaly rate: {y_train.mean():.1%}")
    print(f"Test raw shape:          {X_test.shape}, anomaly rate: {y_test.mean():.1%}")
    print(f"Train transformed shape: {X_train_t.shape}, NaNs: {np.isnan(X_train_t).sum()}")
    print(f"Test transformed shape:  {X_test_t.shape}, NaNs: {np.isnan(X_test_t).sum()}")
    print("Output features:", list(preprocessor.get_feature_names_out()))
