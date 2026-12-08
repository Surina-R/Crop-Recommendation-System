CROP RECOMMENDATION SYSTEM — STUDENT PROJECT
============================================

PROJECT PROBLEM STATEMENT
Develop a basic crop recommendation system that recommends suitable crops based
on user-provided parameters such as soil type, season, rainfall, and water
availability.

1. REQUIREMENTS
- Python 3.14.3 is supported with the pinned pandas 2.3.3 dependency
- Internet is required for initial package installation.
- TabPFN model weights may be downloaded the first time you run its experiment.

2. SET UP THE ENVIRONMENT (Windows PowerShell)
Open PowerShell in this project folder and run:

    py --version
    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    py -m pip install --upgrade pip
    py -m pip install -r requirements.txt

3. RUN THE APPLICATION

    py -m streamlit run app.py

4. WHAT THE APPLICATION DOES
- The saved TabPFN model is used by the website when the fit file is present and loads successfully. Random Forest is used as a fallback. The model predicts historical crop labels using soil type, season and rainfall. Water screening is shown separately and does not override the model ranking.
- The app takes water availability as a fourth user input.
- Water availability is screened separately against the supplied crop reference
  table, using relative low/medium/high water-demand groups.
- Exact crop-name matches only receive a water reference profile. Missing values
  are shown as unavailable rather than being invented.

IMPORTANT LIMITATIONS
- The historical observation dataset does not contain a validated water-
  availability feature. Irrigation method is not the same as water availability.
- The crop-reference table has 105 crop profiles, but only 4 of the 13 historical
  classifier labels have exact matching crop profiles.
- The water requirement unit is not verified in the supplied reference table.
  The water screen therefore uses relative bands derived from the reference data;
  it is a heuristic, not a validated agronomic rule.
- The holdout model metrics are for predicting historical crop labels from three
  input features. They are not real-world crop-suitability accuracy.
- The dataset contains class imbalance and may reflect geography/time patterns.
  Validate this prototype with agronomists and independent field data before use.

5. MODEL EVALUATION (ALREADY COMPLETED)
Both models were evaluated on the same stratified 80/20 holdout split
(random_state=42; 2,069 training rows and 518 test rows):
- Random Forest: accuracy 40.54%, Macro F1 0.339, Weighted F1 0.433
- TabPFN + ManyClassClassifier: accuracy 64.09%, Macro F1 0.506, Weighted F1 0.618
These are historical crop-label prediction metrics, not validated farm suitability.

6. TABPFN MODEL COMPARISON AND APP MODEL
TabPFN and the ManyClass extension are required to build and load the saved TabPFN app model. The extension supports the comparison experiment with multiple crop classes, but its API is experimental. The optional requirements file pins the verified package versions. If the saved TabPFN fit is not present or cannot load, the app falls back to Random Forest.

Install the optional dependencies:

    py -m pip install -r requirements-tabpfn.txt

Then run:

    py compare_tabpfn.py

The script uses the same stratified 80/20 split and random_state=42 as the
Random Forest baseline. It reports accuracy, macro F1, weighted F1 and a
classification report. It creates:
- tabpfn_metrics.json
- tabpfn_classification_report.txt
- model_comparison.csv

The current experiment found higher metrics for TabPFN on this particular holdout split. This does not prove the same performance on new farms, districts or future seasons.
The comparison script may use substantial memory/compute and the first run may
need to download model weights. The ManyClass extension is experimental and its
API may change between releases.

7. KEY FILES
- app.py: Streamlit user interface and recommendation workflow
- assets/crops/farm_hero.webp: local farm hero photograph
- .streamlit/config.toml: light theme and green accent configuration
- random_forest_model.pkl: trained Random Forest pipeline
- model_metrics.json: Random Forest test metrics
- cleaned_crop_observations.csv: cleaned historical crop records
- cleaned_crop_reference.csv: crop profiles with water requirement fields
- train_model.py: reproducible Random Forest training script
- compare_tabpfn.py: optional TabPFN comparison experiment
- build_tabpfn_app_model.py: one-time full-data TabPFN fit for the Streamlit app
- tabpfn_app_model.tabpfn_fit: generated saved TabPFN fit (created by the build script)
- requirements-tabpfn.txt: optional, pinned TabPFN dependencies
- recommendation_logic.py: testable crop and water-screening logic
- test_recommendation_logic.py: offline checks for recommendation logic
- water_screening_notes.txt: description and limitations of water screening
- classification_report.txt: class-wise Random Forest test results
- dataset_cleaning_audit.txt: cleaning decisions and data limitations


8. COMPLETED TABPFN COMPARISON (LATEST)
The TabPFN experiment has now been run successfully on the same 2,069/518
stratified train/test split as Random Forest. Results are in model_comparison.csv
and tabpfn_metrics.json. TabPFN + ManyClassClassifier achieved 64.09% accuracy,
0.5056 macro F1 and 0.6179 weighted F1; Random Forest achieved 40.54%, 0.3390
and 0.4334 respectively. TabPFN was better on all three reported metrics in
this one holdout experiment.

The app integration code now prefers a separately saved TabPFN fit when it
exists, and otherwise safely falls back to Random Forest. To create the fitted
application model, follow Section 9. The measured scores refer to historical
crop-label prediction from soil, season and rainfall only. They are not
validated suitability probabilities.


9. SWITCH THE STREAMLIT APP TO TABPFN
-----------------------------------
The holdout comparison has been completed. TabPFN + ManyClassClassifier
scored 64.09% accuracy, 0.5056 macro F1 and 0.6179 weighted F1, compared
with Random Forest at 40.54%, 0.3390 and 0.4334. These are results from one
stratified holdout split and measure historical crop-label prediction only.

To create the final app model, first install the optional TabPFN dependencies
if they are not already installed:

    py -m pip install -r requirements-tabpfn.txt

Then fit once on all cleaned historical observations and save the fitted model:

    py build_tabpfn_app_model.py

The script saves `tabpfn_app_model.tabpfn_fit` using TabPFN's supported
save/load API and verifies that it can be loaded. It uses all labelled records
for the final application model; this does not change the held-out comparison
metrics. The first run may take several minutes on CPU. Pretrained weights
should already be cached from the comparison run; otherwise TabPFN may ask for
licence acceptance/authentication again.

Then start the app:

    py -m streamlit run app.py

The app automatically prefers the saved TabPFN model. If no saved TabPFN fit
exists, it remains usable with Random Forest and displays a message explaining
how to switch. The optional TabPFN packages are not required just to open the
app with the Random Forest fallback.

The app continues to display water availability as a separate, heuristic
reference-table screen. It is not an input to the historical-label classifier
because validated water-availability labels are not present in the observations.

10. FRONTEND DESIGN AND PERFORMANCE
-----------------------------
The current frontend uses a balanced sage/forest-green design with a compact heading,
grouped four-input form, one highlighted top prediction, three alternative crop cards,
and optional expanders for the complete ranking, water-reference check and model
performance. It does not display course or semester labels.

TabPFN is loaded with device='auto'. Expensive prediction scores are cached on disk
by model version and soil/season/rainfall input. Repeating the same field settings,
or changing only the water-availability selection, reuses the cached model scores.
The first prediction for a new combination can still take longer on CPU.

For this UI-only update, stop Streamlit, extract the updated files over the existing
project folder, keep the .venv folder and the locally generated
`tabpfn_app_model.tabpfn_fit` / `tabpfn_app_model_status.json`, and restart with:

    py -m streamlit run app.py

Do not run the model-building script again just for this frontend update.

The app keeps water availability as a separate heuristic reference-table screen.
It is not an input to the historical-label classifier because validated
water-availability labels are not present in the observations.


PREDICTION SPEED UPDATE
-----------------------
The final model builder uses TabPFN fit_mode="fit_preprocessors" to cache
training-data preprocessing during its one-time fit, improving repeated CPU
predictions. See FAST_INFERENCE_UPDATE.txt and run py build_tabpfn_app_model.py
once after applying the update.
