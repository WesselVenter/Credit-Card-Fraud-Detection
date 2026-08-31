"""
Full evaluation for fraud detection models.

Why Precision-Recall curves instead of ROC here:
With ~0.17% fraud, the negative class dominates so heavily that ROC-AUC
stays high even for weak models (the false positive RATE looks tiny even
with thousands of false positives, since the denominator - all legit
transactions - is huge). Precision-Recall curves focus on the minority
class performance directly and are the standard choice for this level
of imbalance.

Why threshold tuning matters:
The default 0.5 probability threshold is arbitrary. In fraud, the business
cost of a false negative (missed fraud, full loss amount) is typically far
higher than a false positive (a legitimate transaction flagged for review).
We tune the threshold based on that cost asymmetry rather than accepting
the default.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    average_precision_score, roc_auc_score, f1_score
)

from utils import load_config, get_logger
from preprocess import load_data, scale_features, split_data

plt.rcParams["figure.dpi"] = 110


def load_models(path="models/fraud_models.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def get_scores(models, X_test):
    """Get fraud-probability-like scores from each model for comparison."""
    scores = {}
    scores["Logistic Regression"] = models["logistic_regression"].predict_proba(X_test)[:, 1]
    scores["Random Forest (SMOTE)"] = models["random_forest_smote"].predict_proba(X_test)[:, 1]

    # Isolation Forest: decision_function gives anomaly score (lower = more anomalous)
    # Flip sign so higher = more likely fraud, matching the other two models' convention
    iso_raw = -models["isolation_forest"].decision_function(X_test)
    # normalize to [0,1] for comparable plotting
    scores["Isolation Forest (unsupervised)"] = (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min())

    return scores


def plot_pr_curves(scores, y_test, save_dir, logger):
    plt.figure(figsize=(7, 6))
    ap_scores = {}
    for name, score in scores.items():
        precision, recall, _ = precision_recall_curve(y_test, score)
        ap = average_precision_score(y_test, score)
        ap_scores[name] = ap
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

    baseline = y_test.mean()
    plt.axhline(baseline, linestyle="--", color="gray", label=f"Random baseline (AP={baseline:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (all models)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/pr_curves.png", bbox_inches="tight")
    logger.info(f"Saved PR curves to {save_dir}/pr_curves.png")

    for name, ap in ap_scores.items():
        logger.info(f"{name}: Average Precision (PR-AUC) = {ap:.4f}")

    return ap_scores


def tune_threshold(y_test, score, cost_fn=10, cost_fp=1, save_dir="notebooks", logger=None):
    """
    Sweep thresholds and pick the one minimizing total business cost.
    cost_fn: cost of missing a fraud case (false negative)
    cost_fp: cost of a false alarm (false positive review cost)
    These are illustrative weights - a real deployment would use actual
    average fraud loss vs. review cost figures.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold, best_cost = 0.5, np.inf
    costs = []

    for t in thresholds:
        y_pred = (score >= t).astype(int)
        fn = ((y_pred == 0) & (y_test == 1)).sum()
        fp = ((y_pred == 1) & (y_test == 0)).sum()
        total_cost = fn * cost_fn + fp * cost_fp
        costs.append(total_cost)
        if total_cost < best_cost:
            best_cost = total_cost
            best_threshold = t

    if logger:
        logger.info(
            f"Optimal threshold={best_threshold:.2f} minimizing cost "
            f"(FN cost={cost_fn}x, FP cost={cost_fp}x) -> total cost={best_cost}"
        )

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, costs)
    plt.axvline(best_threshold, color="red", linestyle="--", label=f"Optimal = {best_threshold:.2f}")
    plt.xlabel("Decision Threshold")
    plt.ylabel(f"Total Business Cost (FN×{cost_fn} + FP×{cost_fp})")
    plt.title("Threshold Tuning by Business Cost")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/threshold_tuning.png", bbox_inches="tight")

    return best_threshold


def evaluate_at_threshold(y_test, score, threshold, model_name, logger):
    y_pred = (score >= threshold).astype(int)
    logger.info(f"\n=== {model_name} @ threshold={threshold:.2f} ===")
    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"])
    logger.info(f"\n{report}")
    cm = confusion_matrix(y_test, y_pred)
    return cm


def plot_confusion_matrices(cms, save_dir, logger):
    fig, axes = plt.subplots(1, len(cms), figsize=(6 * len(cms), 5))
    if len(cms) == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"], ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrices.png", bbox_inches="tight")
    logger.info(f"Saved confusion matrices to {save_dir}/confusion_matrices.png")


if __name__ == "__main__":
    config = load_config("config.yaml")
    logger = get_logger(__name__, config)

    models = load_models()
    df = load_data(config["data"]["raw_path"])
    df_scaled, _ = scale_features(df, logger)
    X_train, X_test, y_train, y_test = split_data(
        df_scaled,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        logger=logger,
    )

    scores = get_scores(models, X_test)
    ap_scores = plot_pr_curves(scores, y_test, "notebooks", logger)

    # Also log ROC-AUC for comparison, to illustrate why it's misleading here
    for name, score in scores.items():
        roc_auc = roc_auc_score(y_test, score)
        logger.info(f"{name}: ROC-AUC = {roc_auc:.4f} (misleadingly high given imbalance)")

    # Threshold tuning on the best supervised model
    best_model_name = max(
        [n for n in ap_scores if n != "Isolation Forest (unsupervised)"],
        key=lambda n: ap_scores[n]
    )
    logger.info(f"\nBest supervised model by PR-AUC: {best_model_name}")
    best_threshold = tune_threshold(y_test, scores[best_model_name], save_dir="notebooks", logger=logger)

    cms = {}
    cms[f"{best_model_name} (threshold=0.5)"] = evaluate_at_threshold(
        y_test, scores[best_model_name], 0.5, best_model_name, logger
    )
    cms[f"{best_model_name} (tuned threshold={best_threshold:.2f})"] = evaluate_at_threshold(
        y_test, scores[best_model_name], best_threshold, best_model_name, logger
    )
    plot_confusion_matrices(cms, "notebooks", logger)

    logger.info("\nEvaluation complete.")
