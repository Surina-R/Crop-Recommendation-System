"""Pure recommendation and screening logic, kept separate from Streamlit UI."""
from __future__ import annotations

import re
import pandas as pd


def normalise_crop_name(value: object) -> str:
    """Normalise a crop label for conservative exact matching."""
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def prepare_reference(reference: pd.DataFrame) -> pd.DataFrame:
    """Prepare water fields and exact-match keys without inventing missing values."""
    result = reference.copy()
    result["Water_Requirement_Min"] = pd.to_numeric(
        result["Water_Requirement_Min"], errors="coerce"
    )
    result["Water_Requirement_Max"] = pd.to_numeric(
        result["Water_Requirement_Max"], errors="coerce"
    )
    result["_crop_key"] = result["Crop"].map(normalise_crop_name)
    result["_water_midpoint"] = (
        result["Water_Requirement_Min"] + result["Water_Requirement_Max"]
    ) / 2
    return result


def water_demand_band(midpoint: float, low_cut: float, high_cut: float) -> str:
    if pd.isna(midpoint):
        return "Not available"
    if midpoint <= low_cut:
        return "Low relative demand"
    if midpoint <= high_cut:
        return "Medium relative demand"
    return "High relative demand"


def water_alignment(demand_band: str, availability: str) -> str:
    """Ordinal heuristic only; this is not a validated agronomic suitability rule."""
    band_to_level = {
        "Low relative demand": 0,
        "Medium relative demand": 1,
        "High relative demand": 2,
    }
    if demand_band not in band_to_level:
        return "Not assessed — no profile"
    availability_level = {"Low": 0, "Medium": 1, "High": 2}[availability]
    distance = abs(band_to_level[demand_band] - availability_level)
    if distance == 0:
        return "Closest relative match"
    if distance == 1:
        return "Partial relative match"
    return "Largest relative mismatch"


def make_candidate_table(
    model,
    soil: str,
    season: str,
    rainfall: float,
    reference: pd.DataFrame,
    availability: str,
    feature_categories: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, float, float]:
    """Return model candidates annotated with reference-backed water screening."""
    if availability not in {"Low", "Medium", "High"}:
        raise ValueError("availability must be Low, Medium, or High")

    input_row = pd.DataFrame([{
        "Soil_Type": soil,
        "Season": season,
        "Rainfall_mm": rainfall,
    }])
    # Match the complete categorical vocabulary used at TabPFN training time.
    # A one-row categorical Series otherwise has only one category, which can
    # differ from the 25 soil / season levels seen during model fitting.
    # Keep Random Forest input unchanged for its fitted pipeline schema.
    if model.__class__.__name__ == "TabPFNClassifier":
        feature_categories = feature_categories or {}
        for column in ("Soil_Type", "Season"):
            levels = feature_categories.get(column)
            if levels:
                input_row[column] = pd.Categorical(
                    input_row[column].astype(str), categories=levels
                )
            else:
                input_row[column] = input_row[column].astype("category")
    probabilities = model.predict_proba(input_row)[0]
    classes = model.classes_
    return make_candidate_table_from_scores(classes, probabilities, reference, availability)


def make_candidate_table_from_scores(
    classes,
    probabilities,
    reference: pd.DataFrame,
    availability: str,
) -> tuple[pd.DataFrame, float, float]:
    """Build ranked crop candidates from already-computed model scores.

    Separating model inference from water screening lets the app cache the
    expensive TabPFN prediction independently of the selected water level.
    """
    if availability not in {"Low", "Medium", "High"}:
        raise ValueError("availability must be Low, Medium, or High")
    if len(classes) != len(probabilities):
        raise ValueError("classes and probabilities must have the same length")

    prepared = reference if "_crop_key" in reference.columns else prepare_reference(reference)
    profile_lookup = (
        prepared.dropna(subset=["_water_midpoint"])
        .drop_duplicates(subset=["_crop_key"], keep="first")
        .set_index("_crop_key")
    )
    all_midpoints = prepared["_water_midpoint"].dropna()
    if all_midpoints.empty:
        low_cut = high_cut = float("nan")
    else:
        low_cut = float(all_midpoints.quantile(1 / 3))
        high_cut = float(all_midpoints.quantile(2 / 3))

    rows = []
    for crop, score in zip(classes, probabilities):
        key = normalise_crop_name(crop)
        profile = profile_lookup.loc[key] if key in profile_lookup.index else None
        if profile is None:
            min_req = max_req = None
            source_type = "Not available"
            demand = "Not available"
            alignment = "Not assessed — no profile"
            requirement_range = "Not available"
        else:
            min_req = profile["Water_Requirement_Min"]
            max_req = profile["Water_Requirement_Max"]
            source_type = str(profile.get("Water_Source_Type", "Not stated"))
            demand = water_demand_band(profile["_water_midpoint"], low_cut, high_cut)
            alignment = water_alignment(demand, availability)
            if pd.notna(min_req) and pd.notna(max_req):
                requirement_range = f"{float(min_req):g}–{float(max_req):g} (source units)"
            else:
                requirement_range = "Not available"

        rows.append({
            "Crop": str(crop).title(),
            "Historical model score": float(score),
            "Water demand group": demand,
            "Water availability screen": alignment,
            "Water source in reference": source_type,
            "Reference requirement range": requirement_range,
            "Has water profile": profile is not None,
        })

    result = pd.DataFrame(rows)
    # Keep the main candidate list in model-score order. Water screening is
    # displayed separately because only a subset of crop labels has reference
    # profiles; it must not silently override the model ranking.
    result = result.sort_values(
        "Historical model score", ascending=False
    ).reset_index(drop=True)
    return result, low_cut, high_cut
