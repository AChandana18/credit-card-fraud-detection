import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import joblib

# Load and prepare data
df = pd.read_csv("creditcard.csv")
df.drop(columns=['Time'], inplace=True)

X = df.drop(columns=["Class"])  # columns: V1..V28, Amount
y = df["Class"]

# Train/test split (keep a test set for metrics)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Preprocess only 'Amount' (V1..V28 are already PCA-like features)
preprocess = ColumnTransformer(
    transformers=[
        ("amount_scaler", StandardScaler(), ["Amount"]),
    ],
    remainder="passthrough",
)

# Model with class imbalance handling
clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)

pipeline = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", clf),
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
y_proba = pipeline.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)
roc_auc = roc_auc_score(y_test, y_proba)
report = classification_report(y_test, y_pred, output_dict=True)
cm = confusion_matrix(y_test, y_pred)

# Feature importances
feature_names = None
try:
    # Available in newer scikit-learn
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
except Exception:
    # Fallback to original order: Amount first (scaled) then others
    other_cols = [c for c in X.columns if c != "Amount"]
    feature_names = ["amount_scaler__Amount"] + other_cols

importances = pipeline.named_steps["model"].feature_importances_
feature_importances = [
    {"feature": str(name), "importance": float(imp)}
    for name, imp in zip(feature_names, importances)
]
feature_importances = sorted(feature_importances, key=lambda d: d["importance"], reverse=True)

metrics = {
    "roc_auc": float(roc_auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": report,
    "feature_importances": feature_importances,
}

with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

# Save trained pipeline
joblib.dump(pipeline, "fraud_model.pkl")
print("Model saved as fraud_model.pkl and metrics.json written")
print(f"ROC AUC Score: {roc_auc:.4f}")
print(f"Confusion Matrix:\n{cm}")
