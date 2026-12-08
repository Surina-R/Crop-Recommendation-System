"""Train and evaluate the Random Forest historical-label baseline."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = pd.read_csv(HERE / "cleaned_crop_observations.csv")
FEATURES = ["Soil_Type", "Season", "Rainfall_mm"]
TARGET = "Crop"
X = DATA[FEATURES]
y = DATA[TARGET].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            ["Soil_Type", "Season"],
        ),
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            ["Rainfall_mm"],
        ),
    ]
)

model = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

metrics = {
    "model": "Random Forest",
    "features": FEATURES,
    "target": TARGET,
    "rows_total": int(len(DATA)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
    "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
    "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
    "random_state": 42,
    "test_size": 0.20,
    "important_caveat": (
        "These are holdout metrics for historical crop-label prediction using soil, "
        "season and rainfall only. They are not validated four-input crop suitability "
        "or real-world yield metrics."
    ),
}

with (HERE / "random_forest_model.pkl").open("wb") as file:
    pickle.dump(model, file)
(HERE / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
(HERE / "classification_report.txt").write_text(
    classification_report(y_test, predictions, zero_division=0),
    encoding="utf-8",
)
labels = sorted(y.unique())
cm = confusion_matrix(y_test, predictions, labels=labels)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(HERE / "confusion_matrix.csv", index_label="Actual / Predicted")
pd.DataFrame({"Actual": y_test.reset_index(drop=True), "Predicted": pd.Series(predictions)}).to_csv(HERE / "test_predictions.csv", index=False)
print(json.dumps(metrics, indent=2))
