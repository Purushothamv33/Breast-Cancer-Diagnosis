[README (1).md](https://github.com/user-attachments/files/35917449/README.1.md)
# Breast Cancer Diagnosis: Model Comparison

A small, reproducible machine learning project that classifies breast tumours as malignant or benign using the Wisconsin Breast Cancer dataset (bundled with scikit-learn, no download needed).

It compares three models with 5-fold stratified cross-validation, then scores the best one once on a held-out test set.

## Results

| Model | CV accuracy | CV ROC AUC | Test accuracy |
|---|---|---|---|
| Baseline (majority class) | 0.626 | 0.500 | 0.632 |
| Logistic regression | 0.978 | 0.996 | 0.982 |
| Random forest | 0.965 | 0.990 | 0.947 |

Logistic regression was selected by cross-validated ROC AUC. The numbers come from `python train.py` on the default seed (42).

## Project structure

```
.
├── train.py              # Training, evaluation, and saving
├── requirements.txt
├── outputs/              # metrics.json and confusion_matrix.png (created on run)
└── models/               # best_model.joblib (created on run)
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
```

## Method

1. Load the dataset and split 80/20, stratified by class, with a fixed seed.
2. Cross-validate each model on the training split, reporting accuracy, F1, and ROC AUC.
3. Choose the best non-baseline model by cross-validated ROC AUC.
4. Evaluate every model once on the untouched test split and save the best model.

The test set is used only for the final report. Model selection uses cross-validation alone.

## Using the saved model

```python
import joblib
from sklearn.datasets import load_breast_cancer

model = joblib.load("models/best_model.joblib")
X, y = load_breast_cancer(return_X_y=True)
print(model.predict(X[:5]), model.predict_proba(X[:5])[:, 1])
```

## Limitations

- The dataset is small (569 samples), so the test estimates have wide uncertainty.
- This is a learning and portfolio project. It is not a clinical tool and should not be used for medical decisions.
