"""
Generates a synthetic dataset structurally matching the well-known
Kaggle "Credit Card Fraud Detection" dataset (ULB / Worldline).

The real dataset contains 284,807 transactions over 2 days, with 492
frauds (0.172%). Features V1-V28 are PCA components (anonymized for
confidentiality) plus Time and Amount.

NOTE: This is synthetic data built to mirror the real dataset's extreme
class imbalance and the fact that fraud transactions separate somewhat
in PCA space (fraud tends to cluster in certain regions of a few
components, most famously V14, V12, V10, V17 in the real dataset).

To use the REAL dataset instead:
1. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download creditcard.csv
3. Save it to data/creditcard.csv (same column names, no code changes needed)
"""

import numpy as np
import pandas as pd

from utils import load_config

np.random.seed(42)


def generate(config):
    N = 100_000  # balance between statistical stability (enough fraud cases) and file size
    fraud_rate = config["fraud_rate"]
    n_fraud = int(N * fraud_rate)
    n_legit = N - n_fraud

    # Time: seconds elapsed, spread across ~2 days.
    # IMPORTANT: generate independently (uniform, unsorted) so Time carries
    # no artificial correlation with row order/class - a real transaction's
    # timestamp is unrelated to whether it's fraud in this simulation.
    time_all = np.random.uniform(0, 172800, N)

    # Amount: legit transactions - long-tailed, mostly small
    amount_legit = np.round(np.random.exponential(scale=60, size=n_legit), 2)
    # Fraud amounts: real-world pattern is often smaller "test" transactions
    # or occasional large ones - bimodal
    amount_fraud = np.round(
        np.concatenate([
            np.random.exponential(scale=15, size=n_fraud // 2),
            np.random.exponential(scale=300, size=n_fraud - n_fraud // 2),
        ]), 2
    )
    np.random.shuffle(amount_fraud)

    # PCA components V1-V28: legit transactions ~ standard normal (mean 0, std 1)
    # Fraud transactions: shift a handful of components (mimics known real-world
    # separation seen in V14, V12, V10, V17, V4 in the actual dataset)
    n_components = 28
    legit_components = np.random.normal(0, 1, size=(n_legit, n_components))

    fraud_components = np.random.normal(0, 1, size=(n_fraud, n_components))
    # Smaller, noisier shifts with overlap between classes - real fraud detection
    # is hard precisely because fraud does NOT cleanly separate in feature space.
    shift_map = {13: -2.8, 11: -2.4, 9: -2.0, 16: -1.7, 3: 1.5, 17: -1.3}  # 0-indexed
    for col_idx, shift in shift_map.items():
        fraud_components[:, col_idx] += shift + np.random.normal(0, 1.0, n_fraud)

    # Add a fraction of frauds that look almost entirely like normal transactions
    # (the genuinely hard cases that cause false negatives in real systems)
    hard_case_frac = 0.25
    n_hard = int(n_fraud * hard_case_frac)
    hard_idx = np.random.choice(n_fraud, n_hard, replace=False)
    fraud_components[hard_idx] = np.random.normal(0, 1, size=(n_hard, n_components))

    legit_df = pd.DataFrame(legit_components, columns=[f"V{i+1}" for i in range(n_components)])
    legit_df["Amount"] = amount_legit
    legit_df["Class"] = 0

    fraud_df = pd.DataFrame(fraud_components, columns=[f"V{i+1}" for i in range(n_components)])
    fraud_df["Amount"] = amount_fraud
    fraud_df["Class"] = 1

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df["Time"] = time_all  # random assignment, uncorrelated with Class by construction
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    # Reorder columns to match real dataset convention: Time, V1-V28, Amount, Class
    cols = ["Time"] + [f"V{i+1}" for i in range(n_components)] + ["Amount", "Class"]
    df = df[cols]

    return df


if __name__ == "__main__":
    config = load_config("config.yaml")
    df = generate(config)

    # Round to 4 decimal places - plenty of precision for this data, and
    # keeps the CSV file size reasonable for a GitHub repo.
    float_cols = df.select_dtypes(include="float64").columns
    df[float_cols] = df[float_cols].round(4)

    df.to_csv(config["data"]["raw_path"], index=False)
    print(f"Saved {len(df)} rows to {config['data']['raw_path']}")
    print(f"Fraud cases: {(df['Class']==1).sum()} ({(df['Class']==1).mean():.3%})")
