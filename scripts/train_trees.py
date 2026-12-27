from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from xgboost import XGBClassifier

data = pd.read_csv("data/features.csv")
X = data.drop(columns=["Customer ID", "churn"])
y = data["churn"]

# Same split and folds as Day 7, so results are comparable
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=10, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42),
}

rows = []
for name, model in models.items():
    prob = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    pred = (prob >= 0.5).astype(int)
    rows.append({"model": name,
                 "roc_auc": roc_auc_score(y_train, prob),
                 "pr_auc": average_precision_score(y_train, prob),
                 "precision": precision_score(y_train, pred),
                 "recall": recall_score(y_train, pred)})

table = pd.DataFrame(rows).round(3).to_string(index=False)
Path("reports/tree_models.md").write_text(
    f"# Tree models (training data, 5-fold CV)\n\n```\n{table}\n```\n", encoding="utf-8")
print(table)