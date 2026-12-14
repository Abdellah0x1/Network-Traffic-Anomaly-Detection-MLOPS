"""Load the dataset and create a stratified train/test split."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, DROP_COLS, RANDOM_STATE, TARGET_COL, TEST_SIZE


def load_dataset(path: Path = DATA_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the CSV dataset, drop constant columns, and split into X and y.

    Args:
        path: Path to the CSV file.

    Returns:
        Tuple of (features DataFrame X, integer target Series y).
    """
    df = pd.read_csv(path)

    # Drop target and any constant/uninformative columns
    cols_to_drop = [TARGET_COL] + [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    y = df[TARGET_COL].astype(int)

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split to preserve the 90/10 class ratio.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.
        test_size: Fraction of rows to reserve for the test set.
        random_state: Seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,  # Keeps ~10% anomalies in both train and test sets
        random_state=random_state,
    )
