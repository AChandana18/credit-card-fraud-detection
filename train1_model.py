# train1_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Load both datasets
if not os.path.exists("fraud_data.csv") or not os.path.exists("not_fraud_data.csv"):
    raise FileNotFoundError("Missing 'fraud_data.csv' or 'not_fraud_data.csv'. Make sure both files exist.")

fraud_df = pd.read_csv("fraud_data.csv")
not_fraud_df = pd.read_csv("not_fraud_data.csv")

# Combine the datasets
df = pd.concat([fraud_df, not_fraud_df], ignore_index=True)

# Check that both classes exist
if df['Class'].nunique() < 2:
    raise ValueError("Need more samples in each class to stratify. Ensure both fraud and not-fraud data are present.")

# Drop 'Time' if exists
if 'Time' in df.columns:
    df.drop(columns=['Time'], inplace=True)

# Split features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# Scale only 'Amount'
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])

# Save scaler if needed later
joblib.dump(scaler, "scaler.pkl")

# Train-test split
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "fraud_model.pkl")
print("✅ Model trained and saved as fraud_model.pkl")
