"""
Train the crop recommendation classifiers using the same features and algorithms
as the submitted Jupyter Notebook. Run from the project root:
    python train_model.py
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "Crop recommendation dataset.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place 'Crop recommendation dataset.csv' inside the dataset folder."
    )

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df = df.drop_duplicates().dropna(subset=["CROPS"]).copy()

required = [
    "SOIL_PH", "SOIL_PH_HIGH", "CROPDURATION", "CROPDURATION_MAX",
    "TEMP", "MAX_TEMP", "WATERREQUIRED", "WATERREQUIRED_MAX",
    "RELATIVE_HUMIDITY", "RELATIVE_HUMIDITY_MAX", "N", "N_MAX",
    "P", "P_MAX", "K", "K_MAX", "SOWN", "HARVESTED",
    "SOIL", "SEASON", "WATER_SOURCE", "CROPS"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing required columns: {missing}")

month_map = {
    "jan": 1, "january": 1, "feb": 2, "february": 2,
    "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
    "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8,
    "august": 8, "sep": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12,
    "december": 12
}
for col in ["SOWN", "HARVESTED"]:
    df[col] = df[col].astype(str).str.strip().str.lower().map(month_map)
    df[col + "_SIN"] = np.sin(2 * np.pi * df[col] / 12)
    df[col + "_COS"] = np.cos(2 * np.pi * df[col] / 12)

numeric_features = [
    "SOIL_PH", "SOIL_PH_HIGH", "CROPDURATION", "CROPDURATION_MAX",
    "TEMP", "MAX_TEMP", "WATERREQUIRED", "WATERREQUIRED_MAX",
    "RELATIVE_HUMIDITY", "RELATIVE_HUMIDITY_MAX", "N", "N_MAX",
    "P", "P_MAX", "K", "K_MAX", "SOWN_SIN", "SOWN_COS",
    "HARVESTED_SIN", "HARVESTED_COS"
]
categorical_features = ["SOIL", "SEASON", "WATER_SOURCE"]
X = df[numeric_features + categorical_features].copy()
y = df["CROPS"].astype(str).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

models = {
    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ))
    ]),
    "Decision Tree": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]),
    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000))
    ])
}

results = []
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_test, predictions, average="weighted", zero_division=0)
    })

results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
results_df.to_csv(OUTPUT_DIR / "crop_model_comparison.csv", index=False)
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
joblib.dump(best_model, MODEL_DIR / "crop_recommendation_model.pkl")

y_pred = best_model.predict(X_test)
report = classification_report(y_test, y_pred, zero_division=0)
(OUTPUT_DIR / "classification_report.txt").write_text(
    f"Best model: {best_name}\n\n{report}", encoding="utf-8"
)

# Confusion matrix for all crop classes
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
plt.figure(figsize=(20, 17))
sns.heatmap(cm, cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Crop")
plt.ylabel("Actual Crop")
plt.xticks(rotation=90, fontsize=6)
plt.yticks(rotation=0, fontsize=6)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
plt.close()

# Model comparison plots
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, metric in zip(axes, ["Accuracy", "Precision", "Recall", "F1 Score"]):
    ax.bar(results_df["Model"], results_df[metric])
    ax.set_title(metric)
    ax.tick_params(axis="x", rotation=45)
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=180)
plt.close()

# Feature importance from Random Forest, matching the notebook's analysis
rf_model = models["Random Forest"]
feature_names = rf_model.named_steps["preprocessor"].get_feature_names_out()
importances = rf_model.named_steps["classifier"].feature_importances_
importance_df = pd.DataFrame({
    "Feature": feature_names, "Importance": importances
}).sort_values("Importance", ascending=False)
importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
plt.figure(figsize=(12, 8))
top_features = importance_df.head(15).sort_values("Importance")
plt.barh(top_features["Feature"], top_features["Importance"])
plt.title("Top 15 Important Features - Random Forest")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=180)
plt.close()

summary = {
    "dataset_rows_after_cleaning": int(len(df)),
    "dataset_columns": int(pd.read_csv(DATA_PATH).shape[1]),
    "number_of_crop_classes": int(y.nunique()),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "best_model": best_name,
    "best_accuracy": float(results_df.iloc[0]["Accuracy"]),
    "best_f1_score": float(results_df.iloc[0]["F1 Score"])
}
(OUTPUT_DIR / "training_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print("\nTraining completed.")
print(results_df.to_string(index=False))
print(f"\nBest model: {best_name}")
print(f"Saved model: {MODEL_DIR / 'crop_recommendation_model.pkl'}")
