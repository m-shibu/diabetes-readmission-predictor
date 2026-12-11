"""Diabetes Readmission Predictor: Streamlit front end for the trained 30-day readmission model.

Research / education prototype. Not a medical device and not clinically validated.

Project layout expected next to this file:
    features.py                       (the module the saved pipeline was pickled against)
    models/final_pipeline.joblib
    models/decision_threshold.json
    models/model_metadata.json
    models/app_input_schema.json
    models/risk_calibrator.joblib     (optional; written by the v4 notebook)
    assets/shap_global_importance.png (optional)

Two ideas drive the design:
  * The alert decision uses the RAW model score against the frozen threshold.
  * The number shown as "risk" is the CALIBRATED probability when a calibrator ships with the model;
    without one the app says plainly that the score is not a verified probability.
"""
from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
APP_TITLE = "Diabetes Readmission Predictor"
MISSING_OPTION = "Missing"
FALLBACK_PREVALENCE = 0.111       # used only if the model metadata does not record the development prevalence
MAX_BATCH_ROWS = 50_000
VERSION_SENSITIVE_PACKAGES = ["scikit-learn", "xgboost", "pandas"]

FRIENDLY_LABELS = {
    "age": "Age group",
    "admission_type_id": "Admission type",
    "discharge_disposition_id": "Discharge disposition",
    "admission_source_id": "Admission source",
    "time_in_hospital": "Length of hospital stay (days)",
    "num_lab_procedures": "Number of laboratory procedures",
    "num_procedures": "Number of procedures",
    "num_medications": "Number of medications",
    "number_outpatient": "Outpatient visits in previous year",
    "number_emergency": "Emergency visits in previous year",
    "number_inpatient": "Inpatient visits in previous year",
    "number_diagnoses": "Number of diagnoses",
    "max_glu_serum": "Maximum glucose serum result",
    "A1Cresult": "HbA1c result",
    "insulin": "Insulin change",
    "change": "Diabetes medication changed",
    "diabetesMed": "Diabetes medication prescribed",
}
# Columns the model derives from the raw inputs (see features.ClinicalFeatureEngineer).
ENGINEERED_LABELS = {
    "age_midpoint": "Age (band midpoint)",
    "prior_total_visits": "Total prior visits (all types)",
    "medications_per_day": "Medications per hospital day",
    "labs_per_day": "Lab procedures per hospital day",
    "medication_change_count": "Medications changed up or down",
}
FIELD_GROUPS = {
    "Admission and discharge": ["age", "admission_type_id", "admission_source_id", "discharge_disposition_id"],
    "Hospital stay and prior utilization": [
        "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    ],
    "Diabetes treatment and laboratory results": ["max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed"],
}
FIELD_HELP = {
    "time_in_hospital": "Length of this hospital stay, in days.",
    "number_outpatient": "Outpatient encounters recorded in the preceding year.",
    "number_emergency": "Emergency encounters recorded in the preceding year.",
    "number_inpatient": "Inpatient encounters recorded in the preceding year.",
    "A1Cresult": '"None" means the HbA1c test was not measured.',
    "max_glu_serum": '"None" means the glucose serum test was not measured.',
    "age": "The dataset's original age bands.",
}
DEMO_PROFILES = {
    "Routine discharge": {
        "numbers": {"time_in_hospital": 2, "num_lab_procedures": 20, "num_procedures": 0, "num_medications": 6,
                    "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0, "number_diagnoses": 3},
        "categories": {"age": ["[50-60)", "[40-50)"], "admission_type_id": ["elective", "urgent"],
                       "discharge_disposition_id": ["discharged to home", "home"],
                       "admission_source_id": ["physician referral", "clinic referral", "physician"],
                       "max_glu_serum": ["norm", "none"], "A1Cresult": ["norm", "none"],
                       "insulin": ["no", "steady"], "change": ["no"], "diabetesMed": ["yes"]},
    },
    "Frequent inpatient use": {
        "numbers": {"time_in_hospital": 8, "num_lab_procedures": 60, "num_procedures": 2, "num_medications": 25,
                    "number_outpatient": 2, "number_emergency": 2, "number_inpatient": 4, "number_diagnoses": 9},
        "categories": {"age": ["[80-90)", "[70-80)", "[90-100)"], "admission_type_id": ["emergency", "urgent"],
                       "discharge_disposition_id": ["snf", "skilled", "nursing", "rehab", "transferred"],
                       "admission_source_id": ["emergency room", "emergency"],
                       "max_glu_serum": [">300", ">200"], "A1Cresult": [">8", ">7"],
                       "insulin": ["up", "steady"], "change": ["ch"], "diabetesMed": ["yes"]},
    },
}
COLOR_UP = "#b03a2e"      # raises the score
COLOR_DOWN = "#1f6f9f"    # lowers the score


# ---------------------------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained model...")
def load_artifacts(app_dir: str) -> dict[str, Any]:
    root = Path(app_dir)
    paths = {
        "features": root / "features.py",
        "pipeline": root / "models" / "final_pipeline.joblib",
        "threshold": root / "models" / "decision_threshold.json",
        "metadata": root / "models" / "model_metadata.json",
        "schema": root / "models" / "app_input_schema.json",
    }
    missing = [str(p.relative_to(root)) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing deployment artifacts: " + ", ".join(missing))

    # The pickled pipeline refers to features.ClinicalFeatureEngineer, so the module must import first.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    importlib.import_module("features")

    pipeline = joblib.load(paths["pipeline"])
    threshold_data = json.loads(paths["threshold"].read_text(encoding="utf-8"))
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    schema = json.loads(paths["schema"].read_text(encoding="utf-8"))

    threshold = float(threshold_data["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid decision threshold: {threshold}")
    raw_features = list(metadata.get("raw_input_features", list(schema)))
    absent = [f for f in raw_features if f not in schema]
    if absent:
        raise ValueError(f"The input schema is missing model features: {absent}")
    classes = list(getattr(pipeline, "classes_", []))
    if classes and 1 not in classes:
        raise ValueError(f"The pipeline has no positive class 1 (classes: {classes})")
    expected = list(pipeline.named_steps["feature_engineer"].feature_names_in_)
    if expected != raw_features:
        raise ValueError("The model's fitted input columns differ from the metadata/schema inputs "
                         "(wrong or mixed artifact versions).")

    # Optional calibrator (v4 notebook). Failure to load must never stop the app.
    calibrator, calibrator_problem = None, None
    calibrator_path = root / "models" / "risk_calibrator.joblib"
    if calibrator_path.exists():
        try:
            calibrator = joblib.load(calibrator_path)
        except Exception as error:  # e.g. an older features.py that lacks RiskCalibrator
            calibrator_problem = (f"A calibrator file is present but could not be loaded ({error!r}). "
                                  "Update features.py to the version written by the notebook.")

    return {
        "pipeline": pipeline, "threshold": threshold, "threshold_data": threshold_data,
        "metadata": metadata, "schema": schema, "raw_features": raw_features,
        "positive_index": classes.index(1) if classes else 1,
        "calibrator": calibrator, "calibrator_problem": calibrator_problem,
        "model_key": f"{paths['pipeline'].stat().st_mtime_ns}",
        "family": str(metadata.get("model_family", "Unknown")),
    }


def version_mismatches(metadata: dict) -> list[str]:
    """Pickled models can misbehave when scikit-learn, xgboost or pandas differ from training."""
    problems = []
    trained = metadata.get("package_versions", {})
    for package in VERSION_SENSITIVE_PACKAGES:
        wanted = trained.get(package)
        try:
            installed = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            installed = None
        if wanted and installed and wanted != installed:
            problems.append(f"{package}: trained with {wanted}, running {installed}")
    return problems


# ---------------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------------
def category_options(field_schema: dict) -> list[str]:
    options = [str(v) for v in field_schema.get("options", []) if v is not None]
    options = [v for v in options if v.strip().lower() not in {"nan", "<na>"}]
    options = list(dict.fromkeys(options))
    if MISSING_OPTION not in options:
        options.append(MISSING_OPTION)       # "None" is a real dataset category; Missing is a separate choice
    return options


def finite_number(value: Any, fallback: float = 0.0) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else fallback
    except (TypeError, ValueError):
        return fallback


def find_option(options: list[str], phrases: list[str]) -> str:
    candidates = [(o, o.strip().lower()) for o in options if o != MISSING_OPTION]
    for phrase in phrases:
        for original, lowered in candidates:
            if phrase.lower() in lowered:
                return original
    return candidates[0][0] if candidates else MISSING_OPTION


def build_profile(name: str, raw_features: list[str], schema: dict) -> dict[str, Any]:
    spec = DEMO_PROFILES[name]
    profile: dict[str, Any] = {}
    for field in raw_features:
        field_schema = schema[field]
        if field_schema.get("type") == "number":
            value = float(spec["numbers"].get(field, finite_number(field_schema.get("median_observed"))))
            lo, hi = field_schema.get("minimum_observed"), field_schema.get("maximum_observed")
            if lo is not None:
                value = max(value, float(lo))
            if hi is not None:
                value = min(value, float(hi))
            profile[field] = value          # numeric widgets must stay float
        else:
            profile[field] = find_option(category_options(field_schema), spec["categories"].get(field, []))
    return profile


def apply_profile(name: str, raw_features: list[str], schema: dict) -> None:
    for field, value in build_profile(name, raw_features, schema).items():
        st.session_state[f"input_{field}"] = value
    st.session_state.pop("last_result", None)


def coerce_inputs(frame: pd.DataFrame, raw_features: list[str], schema: dict) -> pd.DataFrame:
    """Return exactly the model's input columns, with blanks / 'Missing' turned into NaN."""
    out = frame.loc[:, raw_features].copy()
    for field in raw_features:
        if schema[field].get("type") == "number":
            out[field] = pd.to_numeric(out[field], errors="coerce")
        else:
            def clean(value: Any) -> Any:
                if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
                    return np.nan
                text = str(value).strip()
                return np.nan if text in {"", MISSING_OPTION} else text
            out[field] = out[field].map(clean).astype("object")
    return out


def input_notes(frame: pd.DataFrame, raw_features: list[str], schema: dict) -> list[str]:
    """Plain-language data-quality notes; none of them blocks scoring."""
    notes = []
    for field in raw_features:
        label = FRIENDLY_LABELS.get(field, field)
        column, field_schema = frame[field], schema[field]
        if field_schema.get("type") == "number":
            lo, hi = field_schema.get("minimum_observed"), field_schema.get("maximum_observed")
            n_missing = int(column.isna().sum())
            if n_missing:
                notes.append(f"{label}: {n_missing} missing or non-numeric value(s); the model fills these with its "
                             "training median.")
            if lo is not None and hi is not None:
                n_out = int(((column < lo) | (column > hi)).sum())
                if n_out:
                    notes.append(f"{label}: {n_out} value(s) outside the range seen in training "
                                 f"({lo:g} to {hi:g}); the model is extrapolating there.")
        else:
            known = set(field_schema.get("options", []))
            unseen = column.dropna()[~column.dropna().isin(known)]
            if len(unseen):
                examples = ", ".join(map(str, unseen.unique()[:3]))
                notes.append(f"{label}: {len(unseen)} value(s) not seen in training ({examples}); they are treated as "
                             "an unknown category.")
    return notes


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------
def score_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    raw = bundle["pipeline"].predict_proba(frame)[:, bundle["positive_index"]]
    calibrator = bundle["calibrator"]
    risk = np.clip(np.asarray(calibrator.predict(raw), dtype=float), 0.0, 1.0) if calibrator is not None else raw
    return pd.DataFrame({
        "model_score": raw,
        "estimated_risk": risk,
        "above_review_threshold": raw >= bundle["threshold"],
    }, index=frame.index)


# ---------------------------------------------------------------------------------------------
# Explanations (TreeSHAP), grouped back to the feature each encoded column came from
# ---------------------------------------------------------------------------------------------
def source_feature(name: Any, engineered_columns: list[str]) -> str:
    text = re.sub(r"^[A-Za-z]+__", "", str(name))
    if text.startswith("missingindicator_"):
        text = text[len("missingindicator_"):]
    if text in engineered_columns:
        return text
    for column in sorted(engineered_columns, key=len, reverse=True):
        if text.startswith(column + "_"):
            return column
    return text


def label_for(column: str) -> str:
    return ENGINEERED_LABELS.get(column) or FRIENDLY_LABELS.get(column) or column.replace("_", " ").capitalize()


def pretty_encoded_name(name: Any, engineered_columns: list[str]) -> str:
    text = re.sub(r"^[A-Za-z]+__", "", str(name))
    missing_flag = text.startswith("missingindicator_")
    if missing_flag:
        text = text[len("missingindicator_"):]
    source = source_feature(name, engineered_columns)
    label = label_for(source)
    if missing_flag:
        return f"{label}: value was missing"
    if text == source:
        return label
    category = text[len(source) + 1:]
    return f"{label}: " + ("other (rare category)" if category == "infrequent_sklearn" else category)


def normalize_binary_shap(raw_values: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    if isinstance(raw_values, list):
        values = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0])
    else:
        array = np.asarray(raw_values)
        if array.ndim == 3:
            values = array[:, :, 1 if array.shape[-1] > 1 else 0]
        elif array.ndim == 2:
            values = array
        else:
            raise ValueError(f"Unsupported SHAP array shape {array.shape}")
    expected = np.asarray(expected_value).reshape(-1)
    return values, float(expected[1] if expected.size > 1 else expected[0])


@st.cache_resource(show_spinner=False)
def tree_explainer(_classifier: Any, model_key: str):
    import shap
    return shap.TreeExplainer(_classifier)


def explain_row(bundle: dict, input_frame: pd.DataFrame) -> dict[str, Any]:
    pipeline = bundle["pipeline"]
    engineer = pipeline.named_steps["feature_engineer"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    if bundle["family"] not in {"XGBoost", "Random Forest"}:
        raise NotImplementedError("Local explanations are implemented for tree models (XGBoost, Random Forest).")

    engineered = engineer.transform(input_frame)
    transformed = preprocessor.transform(engineered)
    transformed = np.asarray(transformed.toarray() if hasattr(transformed, "toarray") else transformed, dtype=np.float32)
    encoded_names = list(preprocessor.get_feature_names_out())
    engineered_columns = list(engineer.get_feature_names_out())

    explainer = tree_explainer(classifier, bundle["model_key"])
    values, base = normalize_binary_shap(explainer.shap_values(transformed, check_additivity=False),
                                         explainer.expected_value)
    if values.shape != transformed.shape:
        raise ValueError(f"SHAP shape {values.shape} does not match the transformed row {transformed.shape}")
    row_values = values[0]

    log_odds = bundle["family"] == "XGBoost"
    total = base + float(row_values.sum())
    rebuilt_score = float(1.0 / (1.0 + np.exp(-total))) if log_odds else total

    sources = [source_feature(n, engineered_columns) for n in encoded_names]
    grouped = pd.Series(row_values).groupby(pd.Series(sources, name="source"), sort=False).sum()

    def show_value(column: str) -> str:
        value = engineered[column].iloc[0] if column in engineered.columns else np.nan
        if pd.isna(value):
            return "missing"
        return f"{value:g}" if isinstance(value, (int, float, np.integer, np.floating)) else str(value)

    summary = pd.DataFrame({
        "feature": [label_for(c) for c in grouped.index],
        "value": [show_value(c) for c in grouped.index],
        "contribution": grouped.to_numpy(),
    })
    summary = summary.reindex(summary["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    detail = pd.DataFrame({
        "encoded feature": [pretty_encoded_name(n, engineered_columns) for n in encoded_names],
        "contribution": row_values,
    })
    detail = detail[detail["contribution"].abs() > 1e-9]
    detail = detail.reindex(detail["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    return {"summary": summary, "detail": detail, "base": base, "rebuilt_score": rebuilt_score,
            "scale": "log-odds" if log_odds else "probability"}


def contribution_chart(summary: pd.DataFrame, scale: str, top_n: int = 10):
    top = summary.head(top_n).iloc[::-1]
    labels = [f"{r.feature} = " + textwrap.shorten(str(r.value), width=26, placeholder="...") for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(6.2, 0.4 * len(top) + 1.3))
    colors = [COLOR_UP if v > 0 else COLOR_DOWN for v in top["contribution"]]
    ax.barh(labels, top["contribution"], color=colors)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.tick_params(labelsize=9)
    ax.set_xlabel(f"Effect on the model score ({scale})\nright = raises the score, left = lowers it", fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
# UI pieces
# ---------------------------------------------------------------------------------------------
def pct(value: float) -> str:
    return f"{value:.1%}"


def render_form(bundle: dict) -> tuple[bool, dict[str, Any]]:
    schema, raw_features = bundle["schema"], bundle["raw_features"]
    values: dict[str, Any] = {}
    with st.form("encounter_form", clear_on_submit=False):
        for group_name, fields in FIELD_GROUPS.items():
            available = [f for f in fields if f in raw_features]
            if not available:
                continue
            st.markdown(f"**{group_name}**")
            columns = st.columns(2)
            for i, field in enumerate(available):
                field_schema, key = schema[field], f"input_{field}"
                label = FRIENDLY_LABELS.get(field, field)
                with columns[i % 2]:
                    if field_schema.get("type") == "number":
                        lo, hi = field_schema.get("minimum_observed"), field_schema.get("maximum_observed")
                        help_text = FIELD_HELP.get(field, "")
                        if lo is not None and hi is not None:
                            help_text = (help_text + f" Range seen in training: {lo:g} to {hi:g} "
                                         "(descriptive, not a clinical limit).").strip()
                        values[field] = st.number_input(label, min_value=float(lo) if lo is not None else 0.0,
                                                        step=1.0, format="%.0f", key=key, help=help_text or None)
                    else:
                        values[field] = st.selectbox(label, options=category_options(field_schema), key=key,
                                                     help=FIELD_HELP.get(field))
        submitted = st.form_submit_button("Estimate readmission risk", type="primary")
    return submitted, values


def run_single_prediction(bundle: dict, values: dict[str, Any]) -> dict[str, Any]:
    frame = coerce_inputs(pd.DataFrame([values]), bundle["raw_features"], bundle["schema"])
    scored = score_frame(bundle, frame).iloc[0]
    result: dict[str, Any] = {
        "frame": frame, "score": float(scored["model_score"]), "risk": float(scored["estimated_risk"]),
        "flag": bool(scored["above_review_threshold"]),
        "notes": input_notes(frame, bundle["raw_features"], bundle["schema"]),
        "explanation": None, "explanation_error": None,
    }
    try:
        result["explanation"] = explain_row(bundle, frame)
    except Exception as error:
        result["explanation_error"] = f"{type(error).__name__}: {error}"
    return result


def render_single_result(bundle: dict, result: dict[str, Any]) -> None:
    threshold = bundle["threshold"]
    prevalence = float(bundle["metadata"].get("development_prevalence", FALLBACK_PREVALENCE))
    calibrated = bundle["calibrator"] is not None

    st.markdown("### Result")
    if result["flag"]:
        st.warning("**Above the review threshold.** This encounter's model score is higher than the cut-off chosen on "
                   "development data. Treat it as a prompt for closer review, not as a prediction that this patient "
                   "will be readmitted.")
    else:
        st.success("**Below the review threshold.** This does not mean readmission cannot happen: the model only "
                   "ranks encounters by risk, and some readmissions occur after low scores.")

    cols = st.columns(2)
    if calibrated:
        cols[0].metric("Estimated 30-day readmission risk", pct(result["risk"]),
                       help="Calibrated probability: the share of similar development encounters that were readmitted "
                            "within 30 days. A model estimate, not a clinical assessment.")
        cols[1].metric("Raw model score", pct(result["score"]),
                       help="The uncalibrated model output. The review decision compares this number with the threshold.")
        cols[0].metric("Review threshold (raw score)", pct(threshold))
        cols[1].metric("Versus dataset average", f"{result['risk'] / prevalence:.1f}x",
                       help=f"Dataset-wide 30-day readmission rate: {pct(prevalence)}.")
    else:
        cols[0].metric("Model score (uncalibrated)", pct(result["score"]),
                       help="This model version shipped without a calibration step, so the score is a ranking signal and "
                            "has not been verified as a true probability.")
        cols[1].metric("Review threshold", pct(threshold))
        cols[0].metric("Dataset average rate", pct(prevalence))
        st.caption("This model version has no verified probability calibration, so read the score as a relative risk "
                   "signal rather than a literal percentage chance.")

    for note in result["notes"]:
        st.info(note)

    st.markdown("### Why this score?")
    explanation = result["explanation"]
    if explanation is None:
        st.info("A local explanation is not available for this model "
                f"({result['explanation_error']}).")
    else:
        summary = explanation["summary"]
        up = summary[summary["contribution"] > 0].head(3)
        down = summary[summary["contribution"] < 0].head(3)
        left, right = st.columns(2)
        with left:
            st.markdown("**Mainly raising the score**")
            st.write("\n".join(f"- {r.feature} = {r.value}" for r in up.itertuples()) or "- nothing notable")
        with right:
            st.markdown("**Mainly lowering the score**")
            st.write("\n".join(f"- {r.feature} = {r.value}" for r in down.itertuples()) or "- nothing notable")
        fig = contribution_chart(summary, explanation["scale"])
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"Contributions are SHAP values on the model's {explanation['scale']} scale, grouped by input feature: they "
            "show how far each input moves this encounter's score away from the average score, not a percentage-point "
            "change in risk, and they describe the model, not causes in the patient.")
        if abs(explanation["rebuilt_score"] - result["score"]) > 0.01:
            st.warning("The explanation does not add up to the model score (difference "
                       f"{abs(explanation['rebuilt_score'] - result['score']):.3f}); treat it with caution.")
        with st.expander("All encoded features behind the chart"):
            st.dataframe(explanation["detail"].round(4), hide_index=True)

    with st.expander("How should I read the threshold?"):
        st.write(
            "The threshold was chosen on development data by maximizing the F2 score, which counts finding readmissions "
            "four times as important as avoiding false alarms. A low threshold therefore flags many encounters and most "
            "flagged encounters are not readmitted. The decision rule compares the raw model score with the threshold; "
            "changing the threshold changes who is flagged, not what the model predicts.")


# ---------------------------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------------------------
def template_csv(bundle: dict) -> bytes:
    row = {}
    for field in bundle["raw_features"]:
        field_schema = bundle["schema"][field]
        row[field] = (finite_number(field_schema.get("median_observed")) if field_schema.get("type") == "number"
                      else category_options(field_schema)[0])
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


def render_batch_tab(bundle: dict) -> None:
    raw_features, schema = bundle["raw_features"], bundle["schema"]
    st.write("Score many encounters at once. Your file is processed in memory for this session and is not stored by "
             "the app. **Do not upload names, record numbers or other identifying information.**")
    st.download_button("Download a CSV template", template_csv(bundle), "readmission_input_template.csv", "text/csv")
    with st.expander("Required columns"):
        st.write(", ".join(f"`{f}`" for f in raw_features))
        st.caption('Leave a cell blank or write "Missing" for an unknown value. Extra columns (such as an ID you '
                   "generated yourself) are kept and returned next to the results.")

    upload = st.file_uploader("Upload a CSV file", type=["csv"])
    if upload is None:
        return
    try:
        data = pd.read_csv(upload, keep_default_na=False, na_values=[""], nrows=MAX_BATCH_ROWS + 1)
    except Exception as error:
        st.error(f"The file could not be read as CSV: {error}")
        return
    if data.empty:
        st.error("The file has no rows.")
        return
    if len(data) > MAX_BATCH_ROWS:
        st.error(f"The file has more than {MAX_BATCH_ROWS:,} rows; please split it.")
        return
    absent = [f for f in raw_features if f not in data.columns]
    if absent:
        st.error("These required columns are missing: " + ", ".join(absent))
        return

    frame = coerce_inputs(data, raw_features, schema)
    for note in input_notes(frame, raw_features, schema):
        st.info(note)
    try:
        scored = score_frame(bundle, frame)
    except Exception as error:
        st.error(f"Scoring failed: {error}")
        return

    results = data.copy()
    results["model_score"] = scored["model_score"].round(5)
    if bundle["calibrator"] is not None:
        results["estimated_risk"] = scored["estimated_risk"].round(5)
    results["above_review_threshold"] = scored["above_review_threshold"]
    results["score_rank"] = scored["model_score"].rank(ascending=False, method="first").astype(int)

    flagged = int(scored["above_review_threshold"].sum())
    cols = st.columns(3)
    cols[0].metric("Encounters scored", f"{len(results):,}")
    cols[1].metric("Above review threshold", f"{flagged:,}", f"{flagged / len(results):.1%} of file", delta_color="off")
    cols[2].metric("Mean estimated risk" if bundle["calibrator"] is not None else "Mean model score",
                   pct(float(scored["estimated_risk"].mean())))

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(scored["model_score"], bins=40, color=COLOR_DOWN, alpha=0.85)
    ax.axvline(bundle["threshold"], color=COLOR_UP, ls="--", label=f"Review threshold ({bundle['threshold']:.1%})")
    ax.set_xlabel("Raw model score")
    ax.set_ylabel("Encounters")
    ax.legend()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Highest-scoring encounters**")
    st.dataframe(results.sort_values("score_rank").head(200), hide_index=True)
    st.download_button("Download all results (CSV)", results.to_csv(index=False).encode("utf-8"),
                       "readmission_scores.csv", "text/csv")


# ---------------------------------------------------------------------------------------------
# About tab
# ---------------------------------------------------------------------------------------------
def render_about_tab(bundle: dict) -> None:
    metadata, threshold = bundle["metadata"], bundle["threshold"]
    prevalence = float(metadata.get("development_prevalence", FALLBACK_PREVALENCE))
    st.markdown("### What this is")
    st.write("A research prototype that estimates whether a hospital encounter for a patient with diabetes may be "
             "followed by an unplanned readmission within 30 days. It was built from the UCI *Diabetes 130-US Hospitals* "
             "dataset (1999-2008) for an academic machine-learning project.")

    st.markdown("### Model card")
    rows = [
        ("Model family", bundle["family"]),
        ("Inputs", f"{len(bundle['raw_features'])} raw fields (shown in the form)"),
        ("Review threshold", f"{threshold:.2%} on the raw model score, chosen by maximizing F2 on development "
                              "out-of-fold predictions"),
        ("Probability calibration", (f"Yes ({metadata.get('calibration_method', 'fitted on development data')})"
                                     if bundle["calibrator"] is not None else "Not assessed for this model version")),
        ("Dataset readmission rate", pct(prevalence)),
    ]
    if metadata.get("test_roc_auc") is not None:
        rows.append(("Held-out test performance", f"ROC-AUC {metadata['test_roc_auc']:.3f}, "
                                                    f"PR-AUC {metadata.get('test_pr_auc', float('nan')):.3f} "
                                                    "(patients never seen during development)"))
    rows.append(("Excluded from the model", "race and gender (kept only for fairness audits), patient identifiers"))
    st.table(pd.DataFrame(rows, columns=["Item", "Detail"]).set_index("Item"))

    if bundle["calibrator_problem"]:
        st.warning(bundle["calibrator_problem"])
    problems = version_mismatches(metadata)
    if problems:
        st.warning("Library versions differ from training, which can change results or break loading: "
                   + "; ".join(problems) + ". Pin the versions in requirements.txt.")

    st.markdown("### Limits you should know about")
    st.write(
        "- Historical US data from 1999-2008; practice, coding and populations have changed.\n"
        "- Predicting 30-day readmission from this kind of data is typically hard, so treat any single score as "
        "uncertain; check the held-out test results in the project report for how well it ranks encounters.\n"
        "- It has not been validated on another hospital or period, and it has not been clinically validated.\n"
        "- It describes statistical associations, not causes, and its inputs are limited to what the dataset records.\n"
        "- It must not be used to diagnose, treat, discharge or make decisions about real patients.")

    st.markdown("### Which features matter overall")
    figure_path = APP_DIR / "assets" / "shap_global_importance.png"
    if figure_path.exists():
        st.image(str(figure_path), caption="Global mean absolute SHAP importance from the model-development analysis.")
    else:
        st.info("Add the notebook's shap_global_importance.png to the assets/ folder to show it here.")


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def show_startup_error(error: Exception) -> None:
    st.error("The application could not load its model artifacts.")
    st.exception(error)
    st.markdown("""
**Expected project structure**
```text
project/
├── app.py
├── features.py
├── requirements.txt
├── models/
│   ├── final_pipeline.joblib
│   ├── decision_threshold.json
│   ├── model_metadata.json
│   ├── app_input_schema.json
│   └── risk_calibrator.joblib      (optional)
└── assets/
    └── shap_global_importance.png  (optional)
```""")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🏥", layout="wide", initial_sidebar_state="expanded")
    st.title("🏥 " + APP_TITLE)
    st.caption("Research and education prototype using historical US hospital encounters (1999-2008). "
               "Not a medical diagnosis and not clinically validated.")

    try:
        bundle = load_artifacts(str(APP_DIR))
    except Exception as error:
        show_startup_error(error)
        st.stop()

    raw_features, schema = bundle["raw_features"], bundle["schema"]
    for field in raw_features:                       # first visit: start from a sensible routine-discharge profile
        if f"input_{field}" not in st.session_state:
            apply_profile("Routine discharge", raw_features, schema)
            break

    with st.sidebar:
        st.header("Model")
        st.write(f"**Family:** {bundle['family']}")
        st.write("**Risk scale:** " + ("calibrated probability" if bundle["calibrator"] is not None
                                       else "uncalibrated score"))
        st.write(f"**Review threshold:** {bundle['threshold']:.2%} (raw score)")
        problems = version_mismatches(bundle["metadata"])
        if problems:
            st.warning("Library versions differ from training; see the About tab.")
        st.markdown("---")
        st.subheader("Example encounters")
        st.caption("Illustrative form fillers, not clinical guidance.")
        for profile_name in DEMO_PROFILES:
            if st.button(profile_name, key=f"preset_{profile_name}"):
                apply_profile(profile_name, raw_features, schema)
                st.rerun()
        st.markdown("---")
        st.caption("Do not enter names, record numbers or other identifying information.")

    single_tab, batch_tab, about_tab = st.tabs(["Single encounter", "Batch scoring", "About the model"])
    with single_tab:
        form_column, result_column = st.columns([5, 4], gap="large")   # result stays visible beside the form
        with form_column:
            st.markdown("### Encounter details")
            submitted, values = render_form(bundle)
        with result_column:
            if submitted:
                with st.spinner("Scoring and explaining..."):
                    try:
                        st.session_state["last_result"] = run_single_prediction(bundle, values)
                    except Exception as error:
                        st.session_state.pop("last_result", None)
                        st.error("Prediction failed. Check that the input schema matches the saved model.")
                        st.exception(error)
            result = st.session_state.get("last_result")
            if result is not None:
                render_single_result(bundle, result)
            else:
                st.markdown("### Result")
                st.info("Fill in the encounter details (or pick an example in the sidebar) and press "
                        "**Estimate readmission risk**.")
    with batch_tab:
        render_batch_tab(bundle)
    with about_tab:
        render_about_tab(bundle)


if __name__ == "__main__":
    main()
