"""
Trains and compares three fundamentally different approaches to fraud detection:

1. Logistic Regression with class_weight='balanced' (no resampling)
2. Random Forest trained on SMOTE-resampled data (supervised + resampling)
3. Isolation Forest (unsupervised anomaly detection - doesn't use labels at all
   during training, only for evaluation)

Why compare a supervised vs unsupervised approach:
In production fraud systems, you often don't have labels for every new type
of fraud pattern (fraudsters adapt faster than labeling pipelines). Isolation
Forest represents a genuinely different strategy: flag transactions that look
"weird" relative to normal behavior, with no assumption about what fraud
looks like. Comparing both shows you understand the trade-off between
"learn what fraud looked like historically" vs "learn what normal looks like
and flag deviations."
"""

import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest

from utils import load_config, get_logger
from preprocess import load_data, scale_features, split_data
from smote import smote_oversample


def train_logistic_regression(X_train, y_train, config, logger):
    params = config["models"]["logistic_regression"]
    model = LogisticRegression(
        max_iter=params["max_iter"],
        class_weight=params["class_weight"],
        random_state=config["data"]["random_state"],
    )
    model.fit(X_train, y_train)
    logger.info("Trained Logistic Regression (class_weight='balanced', no resampling).")
    return model


def train_random_forest_smote(X_train, y_train, config, logger):
    smote_params = config["smote"]
    X_res, y_res = smote_oversample(
        X_train.values, y_train.values,
        k_neighbors=smote_params["k_neighbors"],
        target_ratio=smote_params["target_minority_ratio"],
        random_state=config["data"]["random_state"],
    )
    logger.info(
        f"Applied SMOTE: {len(y_train)} -> {len(y_res)} samples "
        f"(fraud count {y_train.sum()} -> {y_res.sum()})"
    )

    params = config["models"]["random_forest"]
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params.get("min_samples_leaf", 1),
        class_weight=params["class_weight"],
        random_state=config["data"]["random_state"],
        n_jobs=-1,
    )
    model.fit(X_res, y_res)
    logger.info("Trained Random Forest on SMOTE-resampled data.")
    return model


def train_isolation_forest(X_train, config, logger):
    """
    Unsupervised: trained WITHOUT labels. Isolation Forest isolates anomalies
    by randomly partitioning the feature space - points that get isolated in
    fewer splits are flagged as more anomalous. We pass no y_train at all,
    faithfully representing how this would work with zero fraud labels.
    """
    params = config["models"]["isolation_forest"]
    model = IsolationForest(
        n_estimators=params["n_estimators"],
        contamination=params["contamination"],
        random_state=config["data"]["random_state"],
        n_jobs=-1,
    )
    model.fit(X_train)  # no y_train - genuinely unsupervised
    logger.info("Trained Isolation Forest (unsupervised, no labels used).")
    return model


if __name__ == "__main__":
    config = load_config("config.yaml")
    logger = get_logger(__name__, config)

    df = load_data(config["data"]["raw_path"])
    df_scaled, scaler = scale_features(df, logger)
    X_train, X_test, y_train, y_test = split_data(
        df_scaled,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        logger=logger,
    )

    logreg = train_logistic_regression(X_train, y_train, config, logger)
    rf_smote = train_random_forest_smote(X_train, y_train, config, logger)
    iso_forest = train_isolation_forest(X_train, config, logger)

    with open("models/fraud_models.pkl", "wb") as f:
        pickle.dump({
            "logistic_regression": logreg,
            "random_forest_smote": rf_smote,
            "isolation_forest": iso_forest,
            "scaler": scaler,
            "feature_names": list(X_train.columns),
        }, f)

    logger.info("Saved all three trained models to models/fraud_models.pkl")
