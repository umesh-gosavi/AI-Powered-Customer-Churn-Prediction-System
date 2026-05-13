# 🤖 AI-Powered Customer Churn Prediction System

## 💡 What Problem Does This Solve?
Every company — whether it's Airtel, Jio, Netflix, or a Bank — 
loses customers every day. The biggest challenge is they never know 
WHO is going to leave BEFORE it actually happens.

This system solves exactly that.

It analyzes customer behavior and predicts — in advance — which 
customer is likely to leave. So the company can act fast, offer 
discounts, and retain them before it's too late.

Retaining one customer is 5x cheaper than acquiring a new one.
This system saves that cost.

## 🛠️ Built With
- Python 3.12
- Pandas & NumPy (Data Cleaning)
- SQLite & SQL (Data Storage & Analysis)
- Scikit-learn — Random Forest (Machine Learning)
- Matplotlib & Seaborn (Visualization)

## 📊 Dataset
- **Source:** Kaggle — Telco Customer Churn (Real World Data)
- **Size:** 7,000+ customer records
- **Features:** Contract type, Monthly charges, Tenure, Services used

## ⚡ What This System Does

### Step 1 — Data Cleaning
Raw data is messy. Missing values removed, 
data types fixed, churn converted to 0/1.

### Step 2 — SQL Analysis
Stored data in SQLite database and ran 
SQL queries to find patterns:
- How many customers churned?
- Which contract type has highest churn?
- What is the churn distribution?

### Step 3 — AI Model
Trained a Random Forest model on 80% data,
tested on 20% data.
Result — 75.76% accuracy on unseen data.

### Step 4 — Visualization
3 charts generated to understand churn patterns visually.

## 💡 Key Insights Discovered
- 📌 Month-to-month contract customers churn the most
- 📌 Higher monthly charges = higher churn risk
- 📌 Tenure is the most important factor — longer a customer stays, less likely they leave
- 📌 Customers with no tech support churn more

## 📷 Output Screenshots
![Churn Distribution](churn_distribution.png)
![Monthly Charges vs Churn](monthly_charges.png)
![Feature Importance](feature_importance.png)

## ▶️ How to Run
```bash
# Install libraries
py -m pip install pandas scikit-learn matplotlib seaborn

# Run the project
py churn.py
```

## 🚀 Future Improvements
- Add more features for better accuracy
- Balance dataset using SMOTE technique
- Deploy as live web app using Streamlit
- Integrate with company CRM system




