# Credit Card Fraud Detection

Detecting fraudulent transactions in a setting where fraud is extremely rare (~0.17% of all transactions) — a far harder imbalance problem than typical classification tasks, and one that requires different tools and different thinking about evaluation.

## Problem

At 0.17% fraud, a model that predicts "not fraud" for every transaction scores 99.83% accuracy while catching zero fraud. This project builds a pipeline that handles that imbalance properly: the right resampling strategy, the right evaluation metric, and a decision threshold chosen by business cost rather than a default.

## Dataset

Transaction data with 28 PCA-anonymized features (V1–V28), plus `Time` and `Amount`. Structure matches the well-known [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, 492 frauds, 0.172%).

> `data/creditcard.csv` in this repo is synthetic data generated to match the real dataset's structure and extreme imbalance (0.17% fraud), with realistic overlap between fraud and legitimate transactions so the classification task isn't trivially easy. To reproduce this project with the original data: download it from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and save it as `data/creditcard.csv` — column names match, no code changes needed.

## Why this project is different from a standard classification task

- **Accuracy is meaningless here.** With this level of imbalance, accuracy tells you almost nothing about whether the model catches fraud.
- **ROC-AUC can be deceptively high** even for weak models, since it's dominated by the (huge) negative class. This project uses **Precision-Recall curves** as the primary evaluation lens instead — the standard choice at this level of imbalance.
- **Three genuinely different strategies are compared**, not just three algorithms:
  1. Class-weighting (Logistic Regression, `class_weight='balanced'`)
  2. Oversampling (Random Forest trained on **SMOTE**-resampled data — implemented from scratch, see `src/smote.py`)
  3. Unsupervised anomaly detection (Isolation Forest, trained with **zero fraud labels**)
- **Threshold tuning by business cost**, not the default 0.5 — since missing a fraud case (false negative) is typically far more expensive than a false alarm.

## Results

| Model | ROC-AUC | PR-AUC (Average Precision) |
|---|---|---|
| **Random Forest (SMOTE)** | 0.909 | **0.573** |
| Logistic Regression | 0.894 | 0.514 |
| Isolation Forest (unsupervised) | 0.803 | 0.030 |

Note the gap between ROC-AUC and PR-AUC for every model — this is the core lesson of the project. ROC-AUC looks strong across the board; PR-AUC reveals how much harder the task actually is.

![Precision-Recall curves](notebooks/pr_curves.png)

### Threshold tuning

Using an illustrative cost model (missing fraud costs 10x a false alarm), the optimal threshold shifts from the default 0.5 to **0.72**:

| Threshold | Precision (Fraud) | Recall (Fraud) | False Alarms |
|---|---|---|---|
| 0.50 (default) | 0.14 | 0.71 | 143 |
| 0.72 (cost-tuned) | 0.86 | 0.56 | 3 |

![Threshold tuning](notebooks/threshold_tuning.png)
![Confusion matrices](notebooks/confusion_matrices.png)

This is the real trade-off a fraud team faces: the tuned threshold cuts false alarms by over 90% at the cost of catching slightly less fraud. Which threshold is "correct" depends on the actual cost ratio in production — a business decision the model informs but doesn't make on its own.

## Key takeaways

1. **Isolation Forest underperforms both supervised models** — expected, since it has no information about historical fraud patterns. Its value is catching genuinely novel fraud types a supervised model has never seen labeled examples of, not raw performance.
2. **SMOTE + Random Forest slightly edges out class-weighted Logistic Regression** on PR-AUC, but Logistic Regression is a strong, much simpler baseline.
3. **The threshold is a business lever, not a modeling afterthought** — tuning it by cost rather than accepting 0.5 changes the false-alarm rate by an order of magnitude.

## Project structure

```
credit-card-fraud-detection/
├── README.md
├── requirements.txt
├── config.yaml               # all parameters (paths, thresholds, model configs) in one place
├── data/
│   └── creditcard.csv
├── notebooks/
│   ├── 01_eda_and_modeling.ipynb
│   ├── pr_curves.png
│   ├── threshold_tuning.png
│   └── confusion_matrices.png
├── src/
│   ├── utils.py               # config loading + logging setup
│   ├── generate_data.py       # synthetic data generator (swap for real Kaggle CSV)
│   ├── preprocess.py          # scaling, stratified train/test split
│   ├── smote.py                # from-scratch SMOTE implementation
│   ├── train.py                 # trains all 3 models (class-weighting, SMOTE, anomaly detection)
│   └── evaluate.py              # PR curves, ROC comparison, threshold tuning, confusion matrices
├── models/
│   └── fraud_models.pkl
└── logs/
    └── pipeline.log            # generated on run
```

## How to run

```bash
pip install -r requirements.txt

# (optional) regenerate the synthetic dataset
python src/generate_data.py

# train all three models
python src/train.py

# full evaluation: PR curves, threshold tuning, confusion matrices
python src/evaluate.py

# or explore interactively
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

All parameters (file paths, model hyperparameters, SMOTE ratio, logging level) live in `config.yaml` — adjust there rather than editing scripts directly.

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, PyYAML

## Possible extensions

- Swap the from-scratch SMOTE for `imbalanced-learn`'s implementation and compare
- Add XGBoost/LightGBM to the model comparison
- Try a cost-sensitive learning approach (custom loss function) instead of post-hoc threshold tuning
- Deploy as a real-time scoring endpoint (Flask/FastAPI) with the tuned threshold baked in
- Add SHAP explanations for individual flagged transactions
