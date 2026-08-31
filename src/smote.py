"""
From-scratch implementation of SMOTE (Synthetic Minority Oversampling
Technique), since imbalanced-learn isn't available in this environment.

Why implement it manually rather than treat it as a black box:
Understanding SMOTE's mechanics (find k nearest minority neighbors,
interpolate between them) is exactly what separates "I called a library
function" from "I understand why this handles imbalance better than
naive duplication" — a common interview follow-up question.

Algorithm:
1. For each minority class sample, find its k nearest neighbors
   (within the minority class only).
2. Randomly pick one neighbor.
3. Create a synthetic sample at a random point along the line segment
   between the original sample and that neighbor.
4. Repeat until the minority class reaches the target ratio.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def smote_oversample(X, y, minority_label=1, k_neighbors=5,
                      target_ratio=0.10, random_state=42):
    """
    X: array-like, shape (n_samples, n_features) - already numeric/scaled
    y: array-like, shape (n_samples,) - binary labels
    target_ratio: desired minority/majority ratio after oversampling
    """
    rng = np.random.RandomState(random_state)

    X = np.asarray(X)
    y = np.asarray(y)

    minority_mask = y == minority_label
    X_minority = X[minority_mask]
    n_minority = X_minority.shape[0]
    n_majority = (~minority_mask).sum()

    target_minority_count = int(target_ratio * n_majority / (1 - target_ratio))
    n_synthetic = max(0, target_minority_count - n_minority)

    if n_synthetic == 0:
        return X, y

    k = min(k_neighbors, n_minority - 1)
    if k < 1:
        raise ValueError("Not enough minority samples to run SMOTE.")

    nn = NearestNeighbors(n_neighbors=k + 1)  # +1 because a point is its own nearest neighbor
    nn.fit(X_minority)
    _, neighbor_idx = nn.kneighbors(X_minority)

    synthetic_samples = np.zeros((n_synthetic, X.shape[1]))
    for i in range(n_synthetic):
        sample_idx = rng.randint(0, n_minority)
        # exclude the point itself (column 0), pick from its k real neighbors
        neighbor_choice = rng.randint(1, k + 1)
        neighbor = X_minority[neighbor_idx[sample_idx, neighbor_choice]]
        original = X_minority[sample_idx]

        gap = rng.uniform(0, 1)
        synthetic_samples[i] = original + gap * (neighbor - original)

    X_resampled = np.vstack([X, synthetic_samples])
    y_resampled = np.concatenate([y, np.full(n_synthetic, minority_label)])

    # shuffle so synthetic samples aren't all clustered at the end
    shuffle_idx = rng.permutation(len(y_resampled))
    return X_resampled[shuffle_idx], y_resampled[shuffle_idx]


if __name__ == "__main__":
    # quick smoke test
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, weights=[0.98, 0.02], random_state=42)
    print("Before SMOTE:", np.bincount(y))
    X_res, y_res = smote_oversample(X, y, target_ratio=0.10)
    print("After SMOTE:", np.bincount(y_res))
