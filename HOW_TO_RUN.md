# 🚀 How to Run Credit Card Fraud Detection - Extended Edition

## 📋 Prerequisites
- Python 3.8 or higher
- All required packages installed

## 🔧 Setup (First Time Only)

### Step 1: Open PowerShell in Project Folder
```powershell
cd "C:\Users\appam\OneDrive\Desktop\23RH1A6618\credit card"
```

### Step 2: Create Virtual Environment (Optional but Recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

**OR install manually:**
```powershell
pip install streamlit pandas numpy matplotlib seaborn scikit-learn joblib
```

---

## 🎯 Running the Application

### Option 1: Full Dataset Mode (Recommended - Has All Extensions)

**Step 1: Train the Model**
```powershell
python train_model.py
```
This will:
- Load `creditcard.csv`
- Train RandomForest model
- Save `fraud_model.pkl` and `metrics.json`

**Step 2: Run the Extended Dashboard**
```powershell
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

---

### Option 2: Split Dataset Mode (fraud_data.csv + not_fraud_data.csv)

**Step 1: Train the Model**
```powershell
python train1_model.py
```

**Step 2: Run Basic App**
```powershell
streamlit run app1.py
```

---

## 🎨 NEW EXTENSIONS ADDED

The extended `app.py` now includes **6 major sections**:

### 1. 🏠 Dashboard Overview
- Enhanced dataset statistics
- Visual comparisons (fraud vs non-fraud)
- Model performance metrics
- Feature importance charts

### 2. 🔍 Single Transaction Prediction
- Load example transactions (fraud/normal)
- Real-time fraud probability
- Risk level visualization (LOW/MEDIUM/HIGH/CRITICAL)
- Visual probability bar chart
- Transaction history tracking

### 3. 📂 Batch Fraud Detection
- Upload CSV files with multiple transactions
- Bulk fraud detection
- Risk distribution charts
- High-risk transaction filtering
- Download results as CSV

### 4. 📊 Advanced Analytics
- Sample dataset analysis
- Actual vs Predicted comparison
- Accuracy, Precision, Recall, F1 metrics
- Amount vs Probability scatter plots
- Feature contribution analysis

### 5. 🚨 Real-time Monitoring
- Simulate live transactions
- Real-time fraud detection
- Alert generation system
- Transaction log display
- Alert history tracking

### 6. 📈 Model Performance
- ROC Curve visualization
- Precision-Recall Curve
- Confusion Matrix heatmap
- Classification report
- Feature importance charts

---

## 📝 Features Overview

### ✨ Key Extensions:
1. **Multi-page Navigation** - Sidebar navigation for easy access
2. **Real-time Monitoring** - Simulated live transaction processing
3. **Alert System** - Automatic alerts for high-risk transactions
4. **Advanced Visualizations** - ROC curves, PR curves, heatmaps
5. **Risk Scoring** - 4-level risk classification (LOW/MEDIUM/HIGH/CRITICAL)
6. **Batch Processing** - Analyze thousands of transactions at once
7. **Transaction History** - Track all predictions
8. **Enhanced Analytics** - Deep insights into model performance

---

## 🐛 Troubleshooting

### Error: "Model not found"
**Solution:** Run `python train_model.py` first to generate the model file.

### Error: "FileNotFoundError: creditcard.csv"
**Solution:** Make sure `creditcard.csv` is in the same folder as the scripts.

### Error: Module not found
**Solution:** Install missing packages: `pip install <package_name>`

### App won't start
**Solution:** 
1. Make sure you're in the correct directory
2. Check if port 8501 is available
3. Try: `streamlit run app.py --server.port 8502`

---

## 📊 Expected Output

When you run `app.py`, you'll see:
- **Sidebar Navigation** with 6 sections
- **Dashboard** with statistics and charts
- **Prediction tools** for single and batch transactions
- **Real-time monitoring** simulation
- **Performance metrics** and visualizations

---

## 💡 Tips

1. **Start with Dashboard Overview** to understand your data
2. **Use Single Transaction Prediction** to test individual cases
3. **Try Batch Detection** with sample CSV files
4. **Check Real-time Monitoring** for live simulation
5. **Review Model Performance** to understand model quality

---

## 📞 Support

If you encounter any issues:
1. Check that all files are in the same directory
2. Verify Python version (3.8+)
3. Ensure all dependencies are installed
4. Check the console for error messages

---

**Created with ❤️ for Innovation Product Development**


