import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# LOAD DATA

df = pd.read_csv("credit_risk_dataset.csv")
print(df.columns)
print("\nDataset Shape:", df.shape)
# HANDLE MISSING VALUES

df.fillna(df.median(numeric_only=True), inplace=True)

# FEATURE ENGINEERING

df["loan_to_income_ratio"] = (
    df["loan_amnt"] / df["person_income"]
)

df["income_per_credit_year"] = (
    df["person_income"] /
    (df["cb_person_cred_hist_length"] + 1)
)

# ENCODE CATEGORICAL FEATURES

categorical_cols = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

encoders = {}

for col in categorical_cols:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])
    encoders[col] = encoder

# FEATURES & TARGET

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# FEATURE SCALING

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# MODELS

models = {
    "Logistic Regression":
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            max_depth=10,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42
        )
}

# TRAIN & EVALUATE

results = []

best_model = None
best_auc = 0

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

    else:
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ])

    if roc_auc > best_auc:
        best_auc = roc_auc
        best_model = model


results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]
)

print("\n")
print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

print(results_df)


# SAVING BEST MODEL

joblib.dump(best_model, "best_credit_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")

print("\nBest model saved as:")
print("best_credit_model.pkl")

print("\nScaler saved as:")
print("scaler.pkl")