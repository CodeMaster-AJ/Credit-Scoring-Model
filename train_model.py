import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
import joblib
import os

# 1. Load dataset
df = pd.read_csv("dataset/german_credit_data.csv")
print("=" * 60)
print("CREDIT SCORING MODEL - TRAINING SCRIPT")
print("=" * 60)

# 2. Drop Unnamed: 0 column
df = df.drop(columns=["Unnamed: 0"])

# 3. Print basic dataset information
print("\n[1] Basic Dataset Information")
print(f"Dataset Shape: {df.shape}")
print(f"Column Names: {list(df.columns)}")
print(f"Missing Values:\n{df.isnull().sum()}")
print(f"\nFirst 5 Rows:\n{df.head()}")

# 4. Handle missing values
df["Saving accounts"] = df["Saving accounts"].fillna("unknown")
df["Checking account"] = df["Checking account"].fillna("unknown")

print(f"\n[2] Missing values after handling:\n{df.isnull().sum()}")

# 5. Create target column Risk using rule-based logic
credit_median = df["Credit amount"].median()
duration_median = df["Duration"].median()

df["Risk"] = 0
condition = (
    (df["Credit amount"] <= credit_median)
    & (df["Duration"] <= duration_median)
    & (df["Checking account"] != "little")
)
df.loc[condition, "Risk"] = 1

print(f"\n[3] Risk Value Counts:")
print(df["Risk"].value_counts())
print(f"\nCredit amount median: {credit_median}")
print(f"Duration median: {duration_median}")

# 6. Separate features and target
X = df.drop(columns=["Risk"])
y = df["Risk"]

# 7. Encode categorical columns using get_dummies
categorical_cols = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
X = pd.get_dummies(X, columns=categorical_cols, drop_first=False)

feature_columns = list(X.columns)
print(f"\n[4] Number of Features after encoding: {len(feature_columns)}")
print(f"Feature columns: {feature_columns}")

# 8. Save feature columns
os.makedirs("models", exist_ok=True)
joblib.dump(feature_columns, "models/feature_columns.pkl")
print("\n[5] Feature columns saved to models/feature_columns.pkl")

# 9. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[6] Train/Test Split")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# 10. Train RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\n[7] Model Training Complete!")

# 11. Evaluate model
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
cm = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"\nConfusion Matrix:")
print(f"              Predicted")
print(f"              Neg   Pos")
print(f"Actual Neg    {cm[0,0]:4d}  {cm[0,1]:4d}")
print(f"       Pos    {cm[1,0]:4d}  {cm[1,1]:4d}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Bad Credit", "Good Credit"]))

# 12. Save trained model
joblib.dump(model, "models/credit_model.pkl")
print("[8] Trained model saved to models/credit_model.pkl")
print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
