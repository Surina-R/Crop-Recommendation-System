"""Streamlit interface for the crop recommendation system."""
from __future__ import annotations

import base64
import html
import json
import pickle
from pathlib import Path

import os
import pandas as pd
import streamlit as st

if "TABPFN_TOKEN" in st.secrets:
    os.environ["TABPFN_TOKEN"] = str(st.secrets["TABPFN_TOKEN"]).strip()

st.write("TabPFN token loaded:", bool(os.environ.get("TABPFN_TOKEN")))

# TEMPORARY TABPFN AUTHENTICATION CHECK
try:
    from tabpfn.browser_auth import ensure_license_accepted
    ensure_license_accepted("tabpfn_3_5")
    st.success("TabPFN authentication successful!")
except Exception as e:
    st.error("TabPFN authentication check failed:")
    st.code(str(e))

from recommendation_logic import make_candidate_table_from_scores, prepare_reference

HERE = Path(__file__).resolve().parent
OBSERVATIONS_FILE = HERE / "cleaned_crop_observations.csv"
REFERENCE_FILE = HERE / "cleaned_crop_reference.csv"
RF_MODEL_FILE = HERE / "random_forest_model.pkl"
RF_METRICS_FILE = HERE / "model_metrics.json"
TABPFN_MODEL_FILE = HERE / "tabpfn_app_model.tabpfn_fit"
TABPFN_METRICS_FILE = HERE / "tabpfn_metrics.json"
CROP_IMAGE_DIR = HERE / "assets" / "crops"
CROP_IMAGE_FILES = {
    "rice": "rice.webp",
    "coconut": "coconut.webp",
    "coffee": "coffee.webp",
    "tea": "tea.webp",
    "ginger": "ginger.webp",
    "pepper": "pepper.webp",
    "arecanut": "arecanut_fruit.webp",
    "cardamom": "cardamom.webp",
    "blackgram": "blackgram.webp",
    "groundnut": "groundnut.webp",
    "cashew": "cashew.webp",
    "cocoa": "cocoa.webp",
    "cotton": "cotton.webp",
}
FARM_HERO_FILE = CROP_IMAGE_DIR / "farm_hero.webp"
GENERIC_FIELD_IMAGE = CROP_IMAGE_DIR / "field_generic.webp"

st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# The app deliberately uses a light palette, including for native form controls.
st.markdown(
    """
    <style>
      :root {
        color-scheme: light;
        --forest: #214b35;
        --forest-deep: #173c2a;
        --green: #3f7854;
        --green-soft: #e9f2e8;
        --sage: #f2f6ef;
        --cream: #fbfcf8;
        --ink: #26372d;
        --muted: #718076;
        --line: #dce6da;
      }
      html, body, [data-testid="stAppViewContainer"] { background: #f7f9f5 !important; }
      .stApp { color: var(--ink) !important; color-scheme: light !important; background: #f7f9f5 !important; }
      [data-testid="stHeader"] { background: rgba(247,249,245,.94) !important; }
      .block-container { max-width: 1160px; padding-top: 1.05rem; padding-bottom: 2.4rem; }
      h1, h2, h3 { color: var(--forest) !important; letter-spacing: -.02em; }
      h1 { font-weight: 780 !important; }
      h2 { font-size: 1.42rem !important; }
      p, label, .stMarkdown { color: var(--ink); }
      .brand-row { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.2rem .1rem .75rem; border-bottom:1px solid #e1e9df; margin-bottom:1.1rem; }
      .brand-name { color:var(--forest); font-size:1.08rem; font-weight:950; letter-spacing:.01em; }
      .brand-tagline { color:#718174; font-size:.8rem; }
      .hero-panel { min-height:270px; height:100%; box-sizing:border-box; display:flex; flex-direction:column; justify-content:center; background:linear-gradient(135deg,#edf4e9 0%,#f7f8ef 100%); border:1px solid #dfe8db; border-radius:18px; padding:2rem 2.05rem; }
      .eyebrow { color:#55745e; font-size:.72rem; font-weight:800; text-transform:uppercase; letter-spacing:.14em; margin-bottom:.7rem; }
      .hero-title { color:var(--forest); font-size:2.25rem; line-height:1.12; font-weight:950; letter-spacing:-.035em; }
      .hero-copy { color:#647468; font-size:1rem; line-height:1.65; margin:.75rem 0 1.05rem; max-width:480px; }
      .hero-tags { display:flex; flex-wrap:wrap; gap:.45rem; }
      .hero-tag { font-size:.7rem; font-weight:700; letter-spacing:.015em; border:1px solid #d7e3d4; color:#49644f; background:rgba(255,255,255,.68); padding:.35rem .58rem; border-radius:999px; }
      .hero-photo { min-height:270px; height:100%; border-radius:18px; border:1px solid #d9e5d5; background-size:cover; background-position:center 53%; box-shadow:0 6px 20px rgba(35,70,48,.06); }
      .section-head { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; margin:1.65rem 0 .9rem; }
      .section-title { color:var(--forest); font-size:1.42rem; font-weight:780; letter-spacing:-.025em; }
      .section-copy { color:var(--muted); font-size:.88rem; margin-top:.18rem; }
      .model-pill { display:inline-block; white-space:nowrap; color:#315e42; background:#e9f2e8; border:1px solid #d6e5d5; border-radius:999px; padding:.43rem .75rem; font-size:.78rem; font-weight:750; }
      div[data-testid="stForm"] { background:#fff !important; border:1px solid var(--line) !important; border-radius:16px !important; padding:1.25rem 1.4rem 1.1rem !important; box-shadow:0 5px 22px rgba(35,70,48,.04); }
      div[data-testid="stForm"] p { color:var(--muted); }
      div[data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#fff !important; color:#25372d !important; border-color:#d5e0d4 !important; border-radius:9px !important; }
      div[data-testid="stSelectbox"] div[data-baseweb="select"] * { color:#25372d !important; }
      div[data-testid="stNumberInput"] div[data-baseweb="input"] > div { background:#fff !important; border-color:#d5e0d4 !important; border-radius:9px !important; }
      div[data-testid="stNumberInput"] input { color:#25372d !important; background:#fff !important; }
      div[data-testid="stNumberInput"] button { color:#315e42 !important; background:#f1f6ef !important; }
      div[data-testid="stFormSubmitButton"] > button { width:100%; background:#39734d !important; color:white !important; border:1px solid #39734d !important; border-radius:10px !important; min-height:2.85rem; font-weight:750 !important; }
      div[data-testid="stFormSubmitButton"] > button:hover { background:#2d603f !important; border-color:#2d603f !important; }
      .input-note { color:#78867b; font-size:.78rem; margin:.55rem 0 0; }
      .crop-strip-title { color:#42634a; font-size:.76rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; margin:1.25rem 0 .55rem; }
      .crop-tile { overflow:hidden; border-radius:12px; background:#fff; border:1px solid var(--line); box-shadow:0 3px 11px rgba(35,70,48,.035); }
      .crop-tile-photo { height:92px; background-size:cover; background-position:center; }
      .crop-tile-label { color:#355540; font-size:.79rem; font-weight:750; padding:.46rem .65rem; }
      .result-heading { color:var(--forest); font-size:1.42rem; font-weight:800; margin:.2rem 0 .5rem; }
      .input-summary { background:#f0f5ed; border:1px solid #e0e9dc; border-radius:10px; color:#586c5d; padding:.62rem .8rem; font-size:.82rem; margin:.25rem 0 .9rem; }
      .best-card { background:linear-gradient(120deg,#edf5e9 0%,#fff 75%); border:1px solid #d8e5d4; border-left:5px solid #4c8058; border-radius:15px; padding:1rem; box-shadow:0 4px 16px rgba(35,70,48,.045); }
      .result-label { color:#63806a; font-size:.7rem; font-weight:850; letter-spacing:.12em; text-transform:uppercase; }
      .recommendation-crop { color:#214b35; font-size:1.85rem; font-weight:850; line-height:1.2; margin-top:.18rem; }
      .recommendation-hint { color:#6e7c72; font-size:.83rem; line-height:1.5; margin-top:.35rem; }
      .score-box { background:#fff; border:1px solid #dce8d9; border-radius:12px; padding:.72rem .6rem; text-align:center; }
      .score-value { color:#315d40; font-size:1.38rem; font-weight:850; }
      .score-caption { color:#768278; font-size:.65rem; line-height:1.3; }
      .candidate-card { overflow:hidden; background:#fff; border:1px solid var(--line); border-radius:13px; height:100%; box-shadow:0 3px 12px rgba(35,70,48,.045); }
      .candidate-card img { width:100%; height:150px; object-fit:cover; display:block; border:0; border-radius:0; }
      .candidate-card-body { padding:.75rem .85rem .85rem; }
      .best-result-card { display:grid; grid-template-columns: minmax(180px, 32%) 1fr auto; gap:1rem; align-items:center; background:linear-gradient(120deg,#edf5e9 0%,#fff 75%); border:1px solid #d8e5d4; border-left:5px solid #4c8058; border-radius:15px; padding:1rem; }
      .best-result-card img { width:100%; height:180px; object-fit:cover; border-radius:10px; display:block; }
      .best-result-text { min-width:0; }
      @media (max-width:700px) { .best-result-card { grid-template-columns:1fr; } .best-result-card img { height:190px; } }
      .candidate-rank { color:#829084; font-size:.68rem; font-weight:800; letter-spacing:.08em; }
      .candidate-name { color:#2d4d37; font-size:1rem; font-weight:800; margin:.22rem 0 .12rem; }
      .candidate-score { color:#718074; font-size:.78rem; }
      [data-testid="stImage"] img { border-radius:11px; border:1px solid #e1e9dd; }
      div[data-testid="stExpander"] { background:#fff !important; border:1px solid var(--line) !important; border-radius:11px !important; }
      [data-testid="stMetric"] { background:#f8faf7; border:1px solid var(--line); border-radius:10px; padding:.65rem .75rem; }
      [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:9px; }
      hr { border-color:#e2eae0; }
      .footer-note { color:#78857b; font-size:.77rem; line-height:1.55; }
      @media (max-width: 700px) {
        .block-container { padding-left:1rem; padding-right:1rem; }
        .hero-panel { min-height:230px; padding:1.3rem; }
        .hero-photo { min-height:190px; }
        .hero-title { font-size:1.75rem; }
        .section-head { align-items:flex-start; flex-direction:column; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def image_as_data_uri(path: Path) -> str:
    """Load a local image as a data URI so the page has no remote image requests."""
    suffix = path.suffix.lower()
    mime = "image/webp" if suffix == ".webp" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@st.cache_resource(show_spinner="Loading the crop prediction model...")
def load_recommender():
    """Load saved TabPFN model when available; otherwise use Random Forest."""
    if TABPFN_MODEL_FILE.exists():
        try:
            from tabpfn.model_loading import load_fitted_tabpfn_model

            fitted_model = load_fitted_tabpfn_model(str(TABPFN_MODEL_FILE), device="auto")
            st.success("Saved TabPFN model loaded successfully!")
            metrics = json.loads(TABPFN_METRICS_FILE.read_text(encoding="utf-8"))
            return fitted_model, "TabPFN", metrics, None
        except Exception as exc:
            with RF_MODEL_FILE.open("rb") as file:
                fallback_model = pickle.load(file)
            fallback_metrics = json.loads(RF_METRICS_FILE.read_text(encoding="utf-8"))
            return fallback_model, "Random Forest", fallback_metrics, str(exc)

    with RF_MODEL_FILE.open("rb") as file:
        fallback_model = pickle.load(file)
    fallback_metrics = json.loads(RF_METRICS_FILE.read_text(encoding="utf-8"))
    return fallback_model, "Random Forest", fallback_metrics, None


@st.cache_data(show_spinner=False)
def load_tables():
    observations = pd.read_csv(OBSERVATIONS_FILE)
    reference = prepare_reference(pd.read_csv(REFERENCE_FILE))
    return observations, reference


def show_technical_error(message: str) -> None:
    st.error("The recommendation could not be generated.")
    with st.expander("View technical details"):
        st.code(message)


def candidate_card(rank: int, crop: str, score: float) -> str:
    safe_crop = html.escape(str(crop))
    photo = crop_image_path(crop)
    if photo is not None:
        photo_uri = image_as_data_uri(photo)
        image_html = f'<img src="{photo_uri}" alt="{safe_crop} crop">'
    else:
        image_html = '<div style="height:150px;display:flex;align-items:center;justify-content:center;background:#eef5eb;font-size:2rem">🌱</div>'
    return f"""
      <div class="candidate-card">
        {image_html}
        <div class="candidate-card-body">
          <div class="candidate-rank">OPTION {rank:02d}</div>
          <div class="candidate-name">{safe_crop}</div>
          <div class="candidate-score">Historical model score: <b>{score:.1%}</b></div>
        </div>
      </div>
    """


def crop_image_path(crop: str) -> Path:
    key = str(crop).strip().lower()
    filename = CROP_IMAGE_FILES.get(key)
    if filename:
        candidate = CROP_IMAGE_DIR / filename
        if candidate.exists():
            return candidate
    return GENERIC_FIELD_IMAGE


def has_crop_photo(crop: str) -> bool:
    return str(crop).strip().lower() in CROP_IMAGE_FILES and crop_image_path(crop).exists()


# Verify core files first.
required = [OBSERVATIONS_FILE, REFERENCE_FILE, RF_MODEL_FILE, RF_METRICS_FILE]
missing = [path.name for path in required if not path.exists()]
if missing:
    st.error("Required project files are missing: " + ", ".join(missing))
    st.info("Keep app.py, the datasets and model files together in the project folder.")
    st.stop()

try:
    model, model_name, metrics, model_warning = load_recommender()
    observations, reference = load_tables()
except Exception as exc:
    st.error("The application could not load its model or datasets.")
    with st.expander("View technical details"):
        st.exception(exc)
    st.stop()

soil_values = sorted(observations["Soil_Type"].dropna().astype(str).unique().tolist())
season_values = sorted(observations["Season"].dropna().astype(str).unique().tolist())
rainfall_values = pd.to_numeric(observations["Rainfall_mm"], errors="coerce").dropna()
rainfall_median = float(rainfall_values.median()) if not rainfall_values.empty else 1000.0

# Compact brand header.
st.markdown(
    """
    <div class="brand-row">
      <div class="brand-name">🌿 &nbsp; Crop Recommendation System</div>
      <div class="brand-tagline">Smarter farming · Better decisions</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Balanced hero: a complete farm photo beside a concise introduction.
hero_text, hero_visual = st.columns([1.04, 1.16], gap="medium")
with hero_text:
    st.markdown(
        """
        <div class="hero-panel">
          <div class="eyebrow">SMART AGRICULTURE · CROP GUIDANCE</div>
          <div class="hero-title">Find the right crop for your field.</div>
          <p class="hero-copy">Explore crop options using soil type, growing season, expected rainfall and water availability.</p>
          <div class="hero-tags"><span class="hero-tag">SOIL TYPE</span><span class="hero-tag">SEASON</span><span class="hero-tag">RAINFALL</span><span class="hero-tag">WATER</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_visual:
    if FARM_HERO_FILE.exists():
        farm_data = image_as_data_uri(FARM_HERO_FILE)
        st.markdown(
            f'<div class="hero-photo" role="img" aria-label="Green agricultural field at sunrise" style="background-image:linear-gradient(0deg,rgba(20,55,34,.12),rgba(20,55,34,.02)),url(\'{farm_data}\');"></div>',
            unsafe_allow_html=True,
        )
    elif (CROP_IMAGE_DIR / "crop_banner.webp").exists():
        st.image(str(CROP_IMAGE_DIR / "crop_banner.webp"), use_container_width=True)

# Short crop-photo ribbon beneath the hero to bring the page to life without clutter.
st.markdown('<div class="crop-strip-title">Crops represented in the dataset</div>', unsafe_allow_html=True)
showcase = ["Rice", "Coconut", "Coffee", "Tea"]
show_cols = st.columns(4, gap="small")
for col, crop_name in zip(show_cols, showcase):
    photo_path = crop_image_path(crop_name)
    with col:
        if photo_path.exists():
            photo_data = image_as_data_uri(photo_path)
            st.markdown(
                f'<div class="crop-tile"><div class="crop-tile-photo" style="background-image:url(\'{photo_data}\');"></div><div class="crop-tile-label">{html.escape(crop_name)}</div></div>',
                unsafe_allow_html=True,
            )

# Input heading and model label.
section_left, section_right = st.columns([2.8, 1])
with section_left:
    st.markdown('<div class="section-head"><div><div class="section-title">Find a crop for your field</div><div class="section-copy">Add a few details to view ranked crop options.</div></div></div>', unsafe_allow_html=True)
with section_right:
    st.markdown(f'<div style="text-align:right"><span class="model-pill">Prediction model · {html.escape(model_name)}</span></div>', unsafe_allow_html=True)

if model_warning:
    st.warning("The saved TabPFN model could not be loaded. The application is using the Random Forest fallback.")
    with st.expander("View TabPFN loading details"):
        st.code(model_warning)

with st.form("crop_recommendation_form"):
    st.markdown("**Field details**")
    st.caption("Enter the soil, growing season, expected rainfall and available water for your field.")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        soil = st.selectbox("Soil type", soil_values, help="Choose the soil category that best describes the field.")
        rainfall = st.number_input(
            "Expected rainfall (mm)", min_value=0.0, max_value=5000.0,
            value=round(rainfall_median, 1), step=10.0,
            help="Enter expected or estimated seasonal rainfall in millimetres.",
        )
    with col2:
        season = st.selectbox("Growing season", season_values)
        availability = st.selectbox(
            "Water availability", ["Low", "Medium", "High"], index=1,
            help="This input is checked separately against the crop reference profiles.",
        )
    submitted = st.form_submit_button("🌱  Recommend crops", use_container_width=True)

st.markdown('<p class="input-note">The first prediction for a new set of field conditions may take longer on a CPU. Matching inputs are cached for faster repeat recommendations.</p>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=128, persist="disk")
def cached_model_scores(
    _model,
    soil_value: str,
    season_value: str,
    rainfall_value: float,
    soil_categories: tuple[str, ...],
    season_categories: tuple[str, ...],
    model_signature: str,
):
    """Cache expensive model inference by field inputs and model version."""
    input_row = pd.DataFrame([{
        "Soil_Type": soil_value,
        "Season": season_value,
        "Rainfall_mm": float(rainfall_value),
    }])
    if _model.__class__.__name__ == "TabPFNClassifier":
        input_row["Soil_Type"] = pd.Categorical(input_row["Soil_Type"].astype(str), categories=list(soil_categories))
        input_row["Season"] = pd.Categorical(input_row["Season"].astype(str), categories=list(season_categories))
    scores = _model.predict_proba(input_row)[0]
    classes = [str(value) for value in _model.classes_]
    return classes, [float(value) for value in scores]


if submitted:
    try:
        active_model_path = TABPFN_MODEL_FILE if model_name == "TabPFN" else RF_MODEL_FILE
        model_stat = active_model_path.stat()
        model_signature = f"{model_name}:{model_stat.st_size}:{model_stat.st_mtime_ns}"
        with st.spinner("Analysing your field details and ranking crop options..."):
            classes, probabilities = cached_model_scores(
                model, soil, season, rainfall, tuple(soil_values), tuple(season_values), model_signature
            )
            ranked, low_cut, high_cut = make_candidate_table_from_scores(
                classes, probabilities, reference, availability
            )
        if ranked.empty:
            raise RuntimeError("The model returned no crop candidates.")
        st.session_state["crop_result"] = {
            "ranked": ranked, "low_cut": low_cut, "high_cut": high_cut,
            "soil": soil, "season": season, "rainfall": rainfall, "availability": availability,
        }
        st.session_state.pop("crop_error", None)
    except Exception as exc:
        st.session_state["crop_error"] = f"{type(exc).__name__}: {exc}"
        st.session_state.pop("crop_result", None)

if st.session_state.get("crop_error"):
    st.markdown("---")
    show_technical_error(st.session_state["crop_error"])
elif "crop_result" in st.session_state:
    result = st.session_state["crop_result"]
    ranked = result["ranked"].copy()
    best = ranked.iloc[0]
    st.markdown("---")
    st.markdown('<div class="result-heading">Your crop recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="input-summary"><b>Field profile</b> &nbsp; {html.escape(result["soil"])} soil &nbsp;·&nbsp; '
        f'{html.escape(result["season"])} season &nbsp;·&nbsp; {result["rainfall"]:,.1f} mm rainfall &nbsp;·&nbsp; '
        f'{html.escape(result["availability"])} water availability</div>',
        unsafe_allow_html=True,
    )
    best_score = float(best["Historical model score"])
    best_photo_path = crop_image_path(best["Crop"])
    if best_photo_path is not None:
        best_image_html = f'<img src="{image_as_data_uri(best_photo_path)}" alt="{html.escape(str(best["Crop"]))} crop">'
    else:
        best_image_html = '<div style="height:180px;display:flex;align-items:center;justify-content:center;background:#eef5eb;border-radius:10px;font-size:2.4rem">🌱</div>'
    st.markdown(
        f'<div class="best-result-card">{best_image_html}'
        f'<div class="best-result-text"><div class="result-label">TOP PREDICTED CROP</div>'
        f'<div class="recommendation-crop">{html.escape(str(best["Crop"]))}</div>'
        f'<div class="recommendation-hint">Highest-ranked historical crop label for the selected field conditions.</div></div>'
        f'<div class="score-box"><div class="score-value">{best_score:.1%}</div><div class="score-caption">HISTORICAL MODEL SCORE</div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Other crop options")
    st.markdown('<p class="section-copy">Ranked by the model from highest to lower historical-label score.</p>', unsafe_allow_html=True)
    other_candidates = ranked.iloc[1:4]
    if not other_candidates.empty:
        card_cols = st.columns(len(other_candidates), gap="medium")
        for idx, (_, row) in enumerate(other_candidates.iterrows(), start=2):
            with card_cols[idx - 2]:
                st.markdown(candidate_card(idx, row["Crop"], float(row["Historical model score"])), unsafe_allow_html=True)

    with st.expander("Water availability reference check"):
        st.write(
            f"Selected water availability: **{result['availability']}**. "
            "This is a separate, rule-based comparison using the supplied crop-reference table. "
            "It is not an input feature used to train TabPFN or Random Forest."
        )
        screened = ranked[ranked["Has water profile"]].copy()
        not_assessed = ranked.loc[~ranked["Has water profile"], "Crop"].tolist()
        if not screened.empty:
            water_display = screened[["Crop", "Water demand group", "Water availability screen", "Water source in reference"]]
            st.dataframe(water_display, use_container_width=True, hide_index=True)
        else:
            st.info("No ranked crop has a matching water-reference profile.")
        if not_assessed:
            st.caption("No matching water profile: " + ", ".join(not_assessed))
        st.caption("Only crops with matching entries in the supplied reference file can be screened. The comparison is heuristic and has not been agronomically validated.")

    with st.expander("Model performance"):
        metric_cols = st.columns(3)
        metric_cols[0].metric("Holdout accuracy", f"{metrics['accuracy']:.1%}")
        metric_cols[1].metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        metric_cols[2].metric("Weighted F1", f"{metrics['weighted_f1']:.3f}")
        st.caption(
            f"Model: {model_name} · Training rows: {metrics.get('train_rows', '—'):,} · "
            f"Test rows: {metrics.get('test_rows', '—'):,} · Crop classes: {metrics.get('class_count', 13)}"
        )
        st.caption("These results measure historical crop-label prediction from soil type, season and rainfall. They are not validated four-input crop-suitability or yield estimates.")

