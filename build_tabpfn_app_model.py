"""Fit the final TabPFN classifier on all cleaned records and save it for Streamlit.

The holdout comparison remains unchanged. This separate final fit uses all
labelled historical observations only after model evaluation is complete.
"""
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "cleaned_crop_observations.csv"
MODEL_FILE = HERE / "tabpfn_app_model.tabpfn_fit"


def main() -> None:
    try:
        from tabpfn import TabPFNClassifier
        from tabpfn.model_loading import save_fitted_tabpfn_model, load_fitted_tabpfn_model
        from tabpfn_extensions.many_class import ManyClassClassifier
    except ImportError as exc:
        raise SystemExit(
            "TabPFN dependencies are missing. Run: "
            "py -m pip install -r requirements-tabpfn.txt"
        ) from exc

    data = pd.read_csv(DATA_FILE)
    features = ["Soil_Type", "Season", "Rainfall_mm"]
    X = data[features].copy()
    X["Soil_Type"] = X["Soil_Type"].astype("category")
    X["Season"] = X["Season"].astype("category")
    X["Rainfall_mm"] = pd.to_numeric(X["Rainfall_mm"], errors="coerce")
    y = data["Crop"].astype(str)

    print(f"Rows: {len(data)} | Crop classes: {y.nunique()}")
    print("Fitting final TabPFN classifier on all cleaned historical observations.")
    print("Inference mode: fit_preprocessors (caches training preprocessing for repeat predictions).")
    print("This one-time build may take longer; subsequent website predictions should be faster.")

    wrapper = ManyClassClassifier(
        estimator=TabPFNClassifier(
            categorical_features_indices=[0, 1],
            random_state=42,
            # Cache training-data preprocessing during the one-time fit.
            # This reduces repeated CPU work for later website predictions.
            # It uses more memory than low_memory, but avoids the larger KV cache.
            fit_mode="fit_preprocessors",
        ),
        random_state=42,
        verbose=1,
    )
    wrapper.fit(X, y)

    if not getattr(wrapper, "no_mapping_needed_", False):
        raise RuntimeError(
            "The installed checkpoint needed ManyClass output coding. "
            "This app builder expects a single underlying fitted estimator."
        )

    fitted_classifier = wrapper.estimators_[0]
    save_fitted_tabpfn_model(fitted_classifier, str(MODEL_FILE))

    # Verify that the saved fit can be reloaded and can predict a known-shaped row.
    reloaded = load_fitted_tabpfn_model(str(MODEL_FILE), device="cpu")
    sample = X.iloc[[0]].copy()
    prediction = str(reloaded.predict(sample)[0])
    info = {
        "model": "TabPFNClassifier",
        "trained_rows": int(len(data)),
        "class_count": int(y.nunique()),
        "features": features,
        "training_target": "historical Crop label",
        "sample_reload_check_prediction": prediction,
        "caveat": (
            "The model predicts historical crop labels from soil, season, and rainfall. "
            "It is not an independently validated four-input crop-suitability model."
        ),
    }
    (HERE / "tabpfn_app_model_status.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(f"Saved and reloaded: {MODEL_FILE.name}")
    print(f"Reload verification prediction: {prediction}")
    print("The Streamlit app will now prefer TabPFN when it starts.")


if __name__ == "__main__":
    main()
