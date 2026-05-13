import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import sqlite3

# --- LOAD DATA ---
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Data Loaded! Shape:", df.shape)

# --- DATA CLEANING ---
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print("Data Cleaned!")

# --- SAVE TO DATABASE ---
conn = sqlite3.connect("churn.db")
df.to_sql("customers", conn, if_exists="replace", index=False)
print("Data Saved to Database!")

# --- SQL ANALYSIS ---
print("\n--- SQL Analysis ---")

cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM customers")
print("Total Customers:", cursor.fetchone()[0])

cursor.execute("SELECT Churn, COUNT(*) FROM customers GROUP BY Churn")
print("Churn Distribution:", cursor.fetchall())

cursor.execute("SELECT Contract, COUNT(*) FROM customers GROUP BY Contract")
print("Contract Types:", cursor.fetchall())

conn.close()

# --- VISUALIZATION ---

# Churn Distribution
plt.figure(figsize=(6,4))
df['Churn'].value_counts().plot(kind='bar', color=['green','red'])
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0=Stay, 1=Leave)")
plt.ylabel("Count")
plt.savefig("churn_distribution.png")
plt.show()

# Monthly Charges vs Churn
plt.figure(figsize=(8,5))
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title("Monthly Charges vs Churn")
plt.savefig("monthly_charges.png")
plt.show()

# --- AI MODEL ---
print("\n--- Building AI Model ---")

# Select Features
features = ['tenure', 'MonthlyCharges', 'TotalCharges']
X = df[features]
y = df['Churn']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))

# Feature Importance
plt.figure(figsize=(6,4))
importance = pd.Series(model.feature_importances_, index=features)
importance.sort_values().plot(kind='barh', color='steelblue')
plt.title("Feature Importance")
plt.savefig("feature_importance.png")
plt.show()

print("\nDone! Model built successfully!")