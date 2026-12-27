from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

data = pd.read_csv("data/features.csv")
X = data.drop(columns=["Customer ID", "churn"])
y = data["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def score(name, y_true, pred, prob):
    return {"model": name,
            "roc_auc": roc_auc_score(y_true, prob),
            "pr_auc": average_precision_score(y_true, prob),
            "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred)}

# Baseline rule: no purchase in the last 90 days means churn
baseline = score("Recency rule", y_train,
                 (X_train["recency_days"] > 90).astype(int), X_train["recency_days"])

# log1p reduces the effect of very large customers
model = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                      LogisticRegression(max_iter=1000))
prob = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
logreg = score("Logistic regression", y_train, (prob >= 0.5).astype(int), prob)

table = pd.DataFrame([baseline, logreg]).round(3).to_string(index=False)
Path("reports/baseline_models.md").write_text(
    f"# Baseline models (training data, 5-fold CV)\n\n```\n{table}\n```\n", encoding="utf-8")
print(table)