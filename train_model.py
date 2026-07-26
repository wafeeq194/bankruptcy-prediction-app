"""
train_model.py
---------------
Trains a bankruptcy-prediction classifier on data/bankruptcy_data.csv
and saves the fitted model, scaler, feature list, and evaluation
metrics into the model/ folder for the Streamlit app to load.

Run:  python train_model.py
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/bankruptcy_data.csv"
TARGET = "Bankrupt"

df = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df.columns if c != TARGET]

X = df[feature_cols]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# RandomForest is the primary model shown in the app
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_proba)

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    "feature_importance": dict(
        sorted(
            zip(feature_cols, model.feature_importances_.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
    ),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "bankrupt_rate": round(float(y.mean()), 4),
    "n_features": len(feature_cols),
}

# Top-15 most important features drive the interactive sliders in the
# app; the rest are still used by the model but held at their dataset
# mean value in the UI (95 sliders would be unusable).
metrics["top_features"] = list(metrics["feature_importance"].keys())[:15]

# Also fit a Logistic Regression as a lightweight comparison model
logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
logreg.fit(X_train_scaled, y_train)
logreg_proba = logreg.predict_proba(X_test_scaled)[:, 1]
metrics["logreg_roc_auc"] = round(roc_auc_score(y_test, logreg_proba), 4)
metrics["logreg_accuracy"] = round(
    accuracy_score(y_test, logreg.predict(X_test_scaled)), 4
)

# Save artifacts
joblib.dump(model, "model/bankruptcy_model.pkl")
joblib.dump(logreg, "model/logreg_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

with open("model/feature_columns.json", "w") as f:
    json.dump(feature_cols, f)

with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Feature stats (min/max/mean) used to build realistic sliders in the app
stats = X.describe().T[["min", "max", "mean", "std"]].round(4)
stats.to_json("model/feature_stats.json", orient="index")

print("Training complete.")
print(json.dumps({k: v for k, v in metrics.items() if k not in
                  ("confusion_matrix", "roc_curve", "feature_importance")}, indent=2))
