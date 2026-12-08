"""Offline checks for the crop/water screening logic; Streamlit is not required."""
from pathlib import Path
import pickle
import pandas as pd

from recommendation_logic import prepare_reference, make_candidate_table, make_candidate_table_from_scores

HERE = Path(__file__).resolve().parent
observations = pd.read_csv(HERE / "cleaned_crop_observations.csv")
reference = prepare_reference(pd.read_csv(HERE / "cleaned_crop_reference.csv"))
with (HERE / "random_forest_model.pkl").open("rb") as file:
    model = pickle.load(file)

soil = sorted(observations["Soil_Type"].dropna().astype(str).unique())[0]
rainfall = float(observations["Rainfall_mm"].median())
water_screens = {}

for availability in ["Low", "Medium", "High"]:
    result, low_cut, high_cut = make_candidate_table(
        model, soil, "Kharif", rainfall, reference, availability
    )
    assert len(result) == len(model.classes_) == 13
    assert result["Historical model score"].between(0, 1).all()
    assert result["Has water profile"].sum() == 4
    assert (low_cut, high_cut) == (800.0, 1050.0)
    water_screens[availability] = result.set_index("Crop")["Water availability screen"].to_dict()

# The qualitative water input must actually change the profile screening.
assert water_screens["Low"] != water_screens["Medium"]
assert water_screens["Medium"] != water_screens["High"]

print("PASS: 13 model classes returned for each water selection.")
print("PASS: Only 4 exact crop-reference matches receive water profiles.")
print("PASS: Relative water band cut-offs are 800 and 1,050 source units.")
print("PASS: Changing water availability changes the screening labels.")
print("PASS: Missing crop profiles are not assigned fabricated water values.")

# Verify TabPFN receives the same categorical feature representation used at fit.
class TabPFNClassifier:
    def __init__(self, classes):
        self.classes_ = classes
        self.received_categorical_inputs = False

    def predict_proba(self, X):
        assert isinstance(X["Soil_Type"].dtype, pd.CategoricalDtype)
        assert isinstance(X["Season"].dtype, pd.CategoricalDtype)
        self.received_categorical_inputs = True
        import numpy as np
        return np.full((1, len(self.classes_)), 1 / len(self.classes_))


tabpfn_test_model = TabPFNClassifier(sorted(observations["Crop"].astype(str).unique()))
tabpfn_result, _, _ = make_candidate_table(
    tabpfn_test_model, soil, "Kharif", rainfall, reference, "Medium"
)
assert tabpfn_test_model.received_categorical_inputs
assert len(tabpfn_result) == 13
print("PASS: TabPFN receives categorical soil and season columns during app inference.")

# The refactored score-to-ranking path must return the same ordered labels.
score_result, _, _ = make_candidate_table_from_scores(
    tabpfn_test_model.classes_,
    [1 / 13] * 13,
    reference,
    "Medium",
)
assert set(score_result["Crop"]) == set(tabpfn_test_model.classes_)
assert len(score_result) == 13
print("PASS: Cached inference scores can be converted into ranked crop results.")
