# app1.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection")

# Select dataset
dataset_choice = st.sidebar.selectbox("📂 Choose Dataset", ["Both", "Fraud Only", "Not Fraud Only"])

@st.cache_data
def load_dataset(choice):
    if choice == "Fraud Only":
        return pd.read_csv("fraud_data.csv")
    elif choice == "Not Fraud Only":
        return pd.read_csv("not_fraud_data.csv")
    else:
        fraud = pd.read_csv("fraud_data.csv")
        not_fraud = pd.read_csv("not_fraud_data.csv")
        return pd.concat([fraud, not_fraud], ignore_index=True)

df = load_dataset(dataset_choice)

# Load model
@st.cache_resource
def load_model():
    try:
        return joblib.load("fraud_model.pkl")
    except FileNotFoundError:
        st.error("❌ Model not found. Run train1_model.py first.")
        return None

model = load_model()

# Overview
st.subheader("📊 Dataset Overview")
st.write("Shape:", df.shape)
st.dataframe(df.head())

# Class distribution
st.subheader("📈 Class Distribution")
fig, ax = plt.subplots()
class_counts = df['Class'].value_counts()
ax.bar(class_counts.index.astype(str), class_counts.values, color="skyblue")
ax.set_xlabel("Class (0 = Not Fraud, 1 = Fraud)")
ax.set_ylabel("Count")
st.pyplot(fig)

# Amount Distribution
st.subheader("💰 Transaction Amount Distribution")
fig2, ax2 = plt.subplots()
sns.histplot(df['Amount'], bins=30, kde=True, ax=ax2)
st.pyplot(fig2)

# Predict
st.markdown("---")
st.header("🔍 Predict Fraud")

# Autofill for fraud example
if st.button("📥 Load Example (Fraud)" if dataset_choice != "Not Fraud Only" else "📥 Load Example (Not Fraud)"):
    sample = df.sample(1).iloc[0]
    for i in range(1, 29):
        st.session_state[f"V{i}"] = float(sample[f"V{i}"])
    st.session_state["Amount"] = float(sample["Amount"])

# Inputs
v_inputs = []
for i in range(1, 29):
    v = st.number_input(f"V{i}", value=st.session_state.get(f"V{i}", 0.0), key=f"V{i}")
    v_inputs.append(v)

amount = st.number_input("Amount", value=st.session_state.get("Amount", 0.0), key="Amount")

# Prediction
if model and st.button("Predict Fraud"):
    input_data = np.array(v_inputs + [amount]).reshape(1, -1)
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    if prediction[0] == 1:
        st.error(f"🚨 Fraud Detected! Probability: {probability:.2f}")
    else:
        st.success(f"✅ Not Fraud. Probability: {probability:.2f}")
