"""
train_model.py
------------------
Trains a Random Forest fraud-detection model on the synthetic dataset,
evaluates it, and saves the model + scaler + metrics for the dashboard.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score
)

os.makedirs("model", exist_ok=True)

df = pd.read_csv("data/creditcard_transactions.csv")

# ---- Feature engineering ----
le_merchant = LabelEncoder()
df["merchant_category_enc"] = le_merchant.fit_transform(df["merchant_category"])

feature_cols = [
    "amount", "hour", "distance_from_home_km", "distance_from_last_txn_km",
    "merchant_category_enc", "txns_last_24h", "is_online", "card_present",
    "is_foreign_txn", "account_age_days"
]

X = df[feature_cols]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

report = classification_report(y_test, y_pred, output_dict=True)
cm = confusion_matrix(y_test, y_pred).tolist()
auc = roc_auc_score(y_test, y_proba)
fpr, tpr, _ = roc_curve(y_test, y_proba)
prec, rec, _ = precision_recall_curve(y_test, y_proba)
f1 = f1_score(y_test, y_pred)

feature_importance = dict(zip(feature_cols, model.feature_importances_.tolist()))

metrics = {
    "classification_report": report,
    "confusion_matrix": cm,
    "roc_auc": auc,
    "f1_score": f1,
    "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    "pr_curve": {"precision": prec.tolist(), "recall": rec.tolist()},
    "feature_importance": feature_importance,
    "feature_cols": feature_cols,
    "test_size": len(y_test),
    "fraud_in_test": int(y_test.sum())
}

joblib.dump(model, "model/fraud_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(le_merchant, "model/merchant_encoder.pkl")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f)

print("Model trained and saved.")
print(f"ROC-AUC: {auc:.4f}  |  F1-score: {f1:.4f}")
print(json.dumps(report["1"], indent=2))
