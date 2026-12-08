"""Compare TabPFN + ManyClassClassifier against the Random Forest baseline.

Both models use the same stratified 80/20 split and random_state=42. TabPFN is
fed the raw soil, season and rainfall columns; current TabPFN versions handle
categorical and missing feature values internally, so this script deliberately
avoids manual one-hot encoding, imputation and scaling.

Water availability is not in the historical observations as a validated
supervised feature, so it is not included in either model comparison.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = pd.read_csv(HERE / "cleaned_crop_observations.csv")
FEATURES = ["Soil_Type", "Season", "Rainfall_mm"]
TARGET = "Crop"

X = DATA[FEATURES].copy()
# Make the two text variables explicitly categorical for TabPFN.
X["Soil_Type"] = X["Soil_Type"].astype("category")
X["Season"] = X["Season"].astype("category")
X["Rainfall_mm"] = pd.to_numeric(X["Rainfall_mm"], errors="coerce")
y = DATA[TARGET].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

try:
    from tabpfn import TabPFNClassifier
    from tabpfn_extensions.many_class import ManyClassClassifier
except ImportError as exc:
    raise SystemExit(
        "TabPFN packages are not installed. From this project folder run: "
        "pip install -r requirements-tabpfn.txt"
    ) from exc

# The dataset has 13 crop labels. ManyClassClassifier handles class counts
# beyond the limit of a given TabPFN checkpoint through output coding.
base_estimator = TabPFNClassifier(
    categorical_features_indices=[0, 1],
    random_state=42,
)
model = ManyClassClassifier(
    estimator=base_estimator,
    random_state=42,
    verbose=1,
)

print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)} | Crop classes: {y.nunique()}")
print("Fitting TabPFN on raw tabular inputs. The first run may download pretrained weights.")
model.fit(X_train, y_train)
predictions = model.predict(X_test)

result = {
    "model": "TabPFN + ManyClassClassifier",
    "features": FEATURES,
    "target": TARGET,
    "rows_total": int(len(DATA)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "class_count": int(y.nunique()),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
    "random_state": 42,
    "test_size": 0.20,
    "caveat": (
        "Holdout metrics measure historical crop-label prediction from soil, season, "
        "and rainfall only. They are not validated four-input crop-suitability metrics."
    ),
}
(HERE / "tabpfn_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
(HERE / "tabpfn_classification_report.txt").write_text(
    classification_report(y_test, predictions, zero_division=0),
    encoding="utf-8",
)

rf = json.loads((HERE / "model_metrics.json").read_text(encoding="utf-8"))
comparison = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "Accuracy": rf["accuracy"],
            "Macro F1": rf["macro_f1"],
            "Weighted F1": rf["weighted_f1"],
        },
        {
            "Model": "TabPFN + ManyClassClassifier",
            "Accuracy": result["accuracy"],
            "Macro F1": result["macro_f1"],
            "Weighted F1": result["weighted_f1"],
        },
    ]
)
comparison.to_csv(HERE / "model_comparison.csv", index=False)
print("\nModel comparison (same held-out split):")
print(comparison.to_string(index=False))
print("\nSaved tabpfn_metrics.json, tabpfn_classification_report.txt, and model_comparison.csv")
