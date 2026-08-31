"""
Preprocessing pipeline for the credit card fraud dataset.

Key differences from a typical tabular pipeline:
- No missing values or categoricals to handle (PCA components are already numeric)
- Amount and Time need scaling since they're on very different scales than
  the PCA components (which are already ~standard normal)
- Stratified split is essential given the extreme imbalance
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import load_config, get_logger


def load_data(path):
    return pd.read_csv(path)


def scale_features(df, logger=None):
    """Scale Time and Amount; V1-V28 are already PCA-normalized."""
    df = df.copy()
    scaler = StandardScaler()
    df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])
    if logger:
        logger.info("Scaled 'Time' and 'Amount' columns.")
    return df, scaler


def split_data(df, target="Class", test_size=0.2, random_state=42, logger=None):
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if logger:
        logger.info(
            f"Split data: train={X_train.shape}, test={X_test.shape}, "
            f"train fraud rate={y_train.mean():.4%}, test fraud rate={y_test.mean():.4%}"
        )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    config = load_config("config.yaml")
    logger = get_logger(__name__, config)

    df = load_data(config["data"]["raw_path"])
    logger.info(f"Loaded {len(df)} rows, {df['Class'].sum()} fraud cases.")

    df_scaled, scaler = scale_features(df, logger)
    X_train, X_test, y_train, y_test = split_data(
        df_scaled,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        logger=logger,
    )
