from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

data = pd.read_csv("data/features.csv")
X = data.drop(columns=["Customer ID", "churn"])
y = data["churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

searches = {
    "logistic_regression": (
        make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                      LogisticRegression(max_iter=1000)),
        {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "random_forest": (
        RandomForestClassifier(random_state=42),
        {"n_estimators": [200, 400], "min_samples_leaf": [5, 10, 30]}),
    "xgboost": (
        XGBClassifier(random_state=42, subsample=0.8, colsample_bytree=0.8),
        {"n_estimators": [100, 200], "max_depth": [2, 3, 4],
         "learning_rate": [0.03, 0.1]}),
}

logs, best = [], {}
for name, (model, grid) in searches.items():
    search = GridSearchCV(model, grid, scoring="roc_auc", cv=cv)
    search.fit(X_train, y_train)
    runs = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    runs.insert(0, "model", name)
    logs.append(runs)
    best[name] = search.best_estimator_
    print(f"{name}: ROC-AUC {search.best_score_:.3f} {search.best_params_}")

pd.concat(logs).to_csv("reports/experiment_log.csv", index=False)
Path("models").mkdir(exist_ok=True)
joblib.dump(best, "models/tuned_models.joblib")