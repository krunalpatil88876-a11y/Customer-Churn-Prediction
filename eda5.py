import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# ===============================
# 1. LOAD DATA
# ===============================

file_path = file_path = "C:/Users/Arth/Downloads/curn2/churn.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError("❌ Put churn.csv inside data folder")

df = pd.read_csv(file_path)

print("✅ Data Loaded:", df.shape)

# ===============================
# 2. DATA CLEANING
# ===============================

df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df.fillna(0, inplace=True)

# ===============================
# 3. ENCODING
# ===============================

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# ===============================
# 4. FEATURES & TARGET
# ===============================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ===============================
# 5. TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 6. LOGISTIC REGRESSION MODEL
# ===============================

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print("\n📊 Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

# ===============================
# 7. XGBOOST MODEL (BEST)
# ===============================

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss'
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)

print("\n🔥 XGBoost Results")
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print(classification_report(y_test, xgb_pred))

# ===============================
# 8. FEATURE IMPORTANCE
# ===============================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": xgb.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n🔥 Top Features:\n", importance.head(10))