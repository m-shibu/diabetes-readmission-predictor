from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Paths and project constants
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
ASSET_DIR = APP_DIR / "assets"
PIPELINE_PATH = MODEL_DIR / "final_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "decision_threshold.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
SCHEMA_PATH = MODEL_DIR / "app_input_schema.json"
FEATURES_MODULE_PATH = APP_DIR / "features.py"
GLOBAL_SHAP_PATH = ASSET_DIR / "shap_global_importance.png"
LOGO_PATH = ASSET_DIR / "project_logo.png"

APP_TITLE = "Diabetes Readmission Predictor"
MISSING_OPTION = "Missing"
REFERENCE_PREVALENCE = 0.111  # Approximate dataset reference rate supplied by the project team.
NEAR_THRESHOLD_MARGIN = 0.01  # UX warning only: within one percentage point of the operating threshold.

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A small amount of styling keeps the app presentable without making the layout fragile.
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1250px;}
      div[data-testid="stMetric"] {background: rgba(128,128,128,0.07); padding: 0.8rem; border-radius: 0.7rem;}
      .small-muted {font-size: 0.86rem; opacity: 0.78;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Artifact loading
# Import features.py before joblib.load because the serialized pipeline
# references features.ClinicalFeatureEngineer.
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained model and project artifacts...")
def load_artifacts(artifact_dir: str):
    root = Path(artifact_dir)
    features_path = root / "features.py"
    model_path = root / "models" / "final_pipeline.joblib"
    threshold_path = root / "models" / "decision_threshold.json"
    metadata_path = root / "models" / "model_metadata.json"
    schema_path = root / "models" / "app_input_schema.json"

    required_paths = [features_path, model_path, threshold_path, metadata_path, schema_path]
    missing = [str(path.relative_to(root)) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "The following deployment artifacts are missing: " + ", ".join(missing)
        )

    # Ensure the custom transformer module is importable under the same module
    # name recorded in the Joblib artifact.
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    importlib.invalidate_caches()
    importlib.import_module("features")

    with model_path.open("rb") as file:
        model = joblib.load(file)
    threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    threshold = float(threshold_data["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid decision threshold in {threshold_path}: {threshold}")

    raw_features = metadata.get("raw_input_features", list(schema.keys()))
    missing_schema = [name for name in raw_features if name not in schema]
    if missing_schema:
        raise ValueError(f"Input schema is missing model features: {missing_schema}")

    # The final pipeline is expected to expose binary classes 0 and 1.
    classes = list(getattr(model, "classes_", []))
    if classes and 1 not in classes:
        raise ValueError(f"The trained pipeline does not contain positive class 1. Classes: {classes}")

    return model, threshold, threshold_data, metadata, schema, raw_features


def show_startup_error(error: Exception) -> None:
    st.error("The application could not load its trained model artifacts.")
    st.exception(error)
    st.markdown(
        """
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
        │   └── app_input_schema.json
        └── assets/
            └── shap_global_importance.png
        ```
        Make sure `features.py` is beside `app.py` and the four model artifacts are inside `models/`.
        """
    )


# -----------------------------------------------------------------------------
# Friendly labels and schema-driven widgets
# -----------------------------------------------------------------------------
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
    "change": "Diabetes medication regimen changed",
    "diabetesMed": "Diabetes medication prescribed",
}

FIELD_GROUPS = {
    "Admission and discharge details": [
        "age", "admission_type_id", "admission_source_id", "discharge_disposition_id",
    ],
    "Hospital stay and prior utilization": [
        "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    ],
    "Diabetes treatment and laboratory results": [
        "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed",
    ],
}

NUMERIC_HELP = {
    "time_in_hospital": "Length of this hospital stay, in days.",
    "number_outpatient": "Outpatient encounters recorded in the preceding year.",
    "number_emergency": "Emergency encounters recorded in the preceding year.",
    "number_inpatient": "Inpatient encounters recorded in the preceding year.",
}

CATEGORICAL_HELP = {
    "A1Cresult": (
        '"None" means the HbA1c test was not measured; "Norm" means normal; '
        ">7 and >8 are the dataset elevated-result categories."
    ),
    "max_glu_serum": (
        '"None" means the maximum glucose serum test was not measured; "Norm" means normal. '
        ">200 and >300 are the dataset elevated-result categories."
    ),
    "age": "Age is represented by the dataset's original age bands.",
    "change": "Ch means a change in the diabetes medication regimen was recorded during this encounter; No means no change was recorded.",
    "insulin": "Up = dose increased; Down = dose decreased; Steady = no dose change; No = insulin was not prescribed.",
}

# Use understandable illustrative starting values instead of the first alphabetically
# sorted category (which can be a child age band or an unusual discharge code).
# These defaults are interface examples, not representative patient data.
INITIAL_CATEGORY_PREFERENCES = {
    "age": ["[50-60)", "[60-70)", "[40-50)"],
    "admission_type_id": ["elective", "urgent"],
    "discharge_disposition_id": ["discharged to home", "home"],
    "admission_source_id": ["physician referral", "clinic referral", "physician"],
    "max_glu_serum": ["none"],
    "A1Cresult": ["none"],
    "insulin": ["no"],
    "change": ["no"],
    "diabetesMed": ["yes"],
}

CATEGORY_DISPLAY_LABELS = {
    "change": {"Ch": "Changed during encounter (Ch)", "No": "No change recorded (No)"},
    "insulin": {
        "No": "No insulin prescribed (No)",
        "Steady": "Insulin dose unchanged (Steady)",
        "Up": "Insulin dose increased (Up)",
        "Down": "Insulin dose decreased (Down)",
    },
    "diabetesMed": {"Yes": "Diabetes medication prescribed (Yes)", "No": "No diabetes medication prescribed (No)"},
    "A1Cresult": {
        "None": "Not measured (None)", "Norm": "Normal (Norm)",
        ">7": "Above 7 (dataset category >7)", ">8": "Above 8 (dataset category >8)",
    },
    "max_glu_serum": {
        "None": "Not measured (None)", "Norm": "Normal (Norm)",
        ">200": "Above 200 (dataset category >200)", ">300": "Above 300 (dataset category >300)",
    },
}


def _as_finite_number(value: Any, fallback: float = 0.0) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else fallback
    except (TypeError, ValueError):
        return fallback


def get_category_options(field: str, field_schema: dict) -> list[str]:
    options = [str(value) for value in field_schema.get("options", []) if value is not None]
    options = [value for value in options if value.strip().lower() not in {"nan", "<na>"}]
    # Keep the literal dataset category "None"; add a separate Missing choice.
    options = list(dict.fromkeys(options))
    if MISSING_OPTION not in options:
        options.append(MISSING_OPTION)
    return options


def format_category_option(field: str, value: str) -> str:
    """Show a readable label while preserving the original model category value."""
    if value == MISSING_OPTION:
        return "Missing / not recorded"
    if value in CATEGORY_DISPLAY_LABELS.get(field, {}):
        return CATEGORY_DISPLAY_LABELS[field][value]
    # The administrative lookup values are already descriptive strings.
    if field in {"admission_type_id", "discharge_disposition_id", "admission_source_id"}:
        return value.replace("_", " ").strip().capitalize()
    return value


def _find_option(options: list[str], phrases: list[str], fallback: str | None = None) -> str:
    searchable = [(option, option.strip().lower()) for option in options if option != MISSING_OPTION]
    for phrase in phrases:
        target = phrase.lower()
        for original, normalized in searchable:
            if target == normalized or target in normalized:
                return original
    if fallback and fallback in options:
        return fallback
    return options[0] if options else MISSING_OPTION


def build_demo_profile(profile_name: str, raw_features: list[str], schema: dict) -> dict[str, Any]:
    """Create a reproducible illustrative form profile using only valid schema choices.

    These are demo scenarios, not clinical advice or validated risk categories.
    """
    high = profile_name == "Frequent inpatient-use demo"
    profile: dict[str, Any] = {}

    low_numeric = {
        "time_in_hospital": 2,
        "num_lab_procedures": 20,
        "num_procedures": 0,
        "num_medications": 6,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "number_diagnoses": 3,
    }
    high_numeric = {
        "time_in_hospital": 8,
        "num_lab_procedures": 60,
        "num_procedures": 2,
        "num_medications": 25,
        "number_outpatient": 2,
        "number_emergency": 2,
        "number_inpatient": 4,
        "number_diagnoses": 9,
    }

    low_categories = {
        "age": ["[50-60)", "[40-50)"],
        "admission_type_id": ["elective", "urgent"],
        "discharge_disposition_id": ["discharged to home", "home"],
        "admission_source_id": ["physician referral", "clinic referral", "physician"],
        "max_glu_serum": ["norm", "none"],
        "A1Cresult": ["norm", "none"],
        "insulin": ["no", "steady"],
        "change": ["no"],
        "diabetesMed": ["yes"],
    }
    high_categories = {
        "age": ["[80-90)", "[70-80)", "[90-100)"],
        "admission_type_id": ["emergency", "urgent"],
        "discharge_disposition_id": ["snf", "skilled", "nursing", "rehabilitation", "transferred"],
        "admission_source_id": ["emergency room", "emergency"],
        "max_glu_serum": [">300", ">200"],
        "A1Cresult": [">8", ">7"],
        "insulin": ["up", "steady"],
        "change": ["ch", "yes"],
        "diabetesMed": ["yes"],
    }

    for field in raw_features:
        field_schema = schema[field]
        field_type = field_schema.get("type")
        if field_type == "number":
            source = high_numeric if high else low_numeric
            default = _as_finite_number(field_schema.get("median_observed"), 0.0)
            proposed = float(source.get(field, default))
            observed_min = field_schema.get("minimum_observed")
            observed_max = field_schema.get("maximum_observed")
            if observed_min is not None:
                proposed = max(proposed, float(observed_min))
            if observed_max is not None:
                proposed = min(proposed, float(observed_max))
            # Keep every numeric widget value as float: Streamlit requires the
            # session-state value type to match the number_input min/step types.
            profile[field] = float(proposed)
        else:
            options = get_category_options(field, field_schema)
            candidates = (high_categories if high else low_categories).get(field, [])
            profile[field] = _find_option(options, candidates)
    return profile


def initialize_widget_state(raw_features: list[str], schema: dict) -> None:
    for field in raw_features:
        key = f"input_{field}"
        if key in st.session_state:
            continue
        field_schema = schema[field]
        if field_schema.get("type") == "number":
            st.session_state[key] = _as_finite_number(field_schema.get("median_observed"), 0.0)
        else:
            options = get_category_options(field, field_schema)
            preferred = INITIAL_CATEGORY_PREFERENCES.get(field, [])
            st.session_state[key] = _find_option(
                options, preferred, fallback=MISSING_OPTION
            )


def render_input_form(raw_features: list[str], schema: dict) -> tuple[bool, dict[str, Any]]:
    values: dict[str, Any] = {}
    with st.form("encounter_input_form", clear_on_submit=False, enter_to_submit=False):
        st.subheader("Hospital encounter information")
        st.caption(
            "Enter one hospital encounter. The form fields are the 17 raw inputs expected by the trained model. "
            "Initial values are illustrative starting values; replace them with encounter details or use a sidebar demo preset."
        )
        for group_name, group_fields in FIELD_GROUPS.items():
            available = [field for field in group_fields if field in raw_features]
            if not available:
                continue
            st.markdown(f"**{group_name}**")
            columns = st.columns(2)
            for index, field in enumerate(available):
                field_schema = schema[field]
                label = FRIENDLY_LABELS.get(field, field.replace("_", " ").title())
                widget_key = f"input_{field}"
                with columns[index % 2]:
                    if field_schema.get("type") == "number":
                        default = _as_finite_number(field_schema.get("median_observed"), 0.0)
                        if widget_key not in st.session_state:
                            st.session_state[widget_key] = default
                        help_parts = []
                        if field in NUMERIC_HELP:
                            help_parts.append(NUMERIC_HELP[field])
                        min_observed = field_schema.get("minimum_observed")
                        max_observed = field_schema.get("maximum_observed")
                        if min_observed is not None and max_observed is not None:
                            help_parts.append(
                                f"Training-data observed range: {min_observed:g} to {max_observed:g}. "
                                "This is descriptive, not a clinical limit."
                            )
                        minimum_value = (
                            float(min_observed) if min_observed is not None else 0.0
                        )
                        values[field] = st.number_input(
                            label,
                            min_value=minimum_value,
                            step=1.0,
                            format="%.0f",
                            key=widget_key,
                            help=" ".join(help_parts) if help_parts else None,
                        )
                    else:
                        options = get_category_options(field, field_schema)
                        if widget_key not in st.session_state or st.session_state[widget_key] not in options:
                            st.session_state[widget_key] = options[0] if options else MISSING_OPTION
                        values[field] = st.selectbox(
                            label,
                            options=options,
                            key=widget_key,
                            help=CATEGORICAL_HELP.get(field),
                            format_func=lambda value, field=field: format_category_option(field, value),
                        )
        st.markdown("---")
        submitted = st.form_submit_button("Predict 30-day readmission", type="primary", use_container_width=True)

    # The explicit Missing UI option is passed as np.nan so the fitted pipeline's
    # imputer handles it exactly as it did during model training.
    normalized_values = {
        field: (np.nan if value == MISSING_OPTION else value)
        for field, value in values.items()
    }
    return submitted, normalized_values


ENGINEERED_SHAP_LABELS = {
    "age_midpoint": "Approximate age (age-band midpoint)",
    "prior_total_visits": "Total previous-year healthcare visits",
    "medications_per_day": "Medications per hospital day",
    "labs_per_day": "Laboratory procedures per hospital day",
    "medication_change_count": "Number of diabetes medications changed",
}


def clean_shap_feature_name(name: Any, encoded_value: float | None = None) -> str:
    """Translate transformed pipeline feature names into presentation-friendly labels."""
    text = str(name)
    if "__" in text:
        text = text.split("__", 1)[1]

    if text in ENGINEERED_SHAP_LABELS:
        return ENGINEERED_SHAP_LABELS[text]

    for raw_field in sorted(FRIENDLY_LABELS, key=len, reverse=True):
        friendly = FRIENDLY_LABELS[raw_field]
        if text == raw_field:
            return friendly
        prefix = raw_field + "_"
        if text.startswith(prefix):
            category = text[len(prefix):]
            category_label = format_category_option(raw_field, category)
            if encoded_value is not None:
                state = "selected" if float(encoded_value) >= 0.5 else "not selected"
                return f"{friendly}: {category_label} ({state})"
            return f"{friendly}: {category_label}"

    # Handle engineered diagnosis features if present in a future model variant.
    if text.endswith("_chapter"):
        diagnosis = text.replace("_chapter", "").replace("diag_", "Diagnosis ")
        return f"{diagnosis.title()} chapter"
    return text.replace("_", " ").strip().capitalize()


def normalize_binary_shap_values(raw_values: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    if isinstance(raw_values, list):
        values = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0])
    else:
        array = np.asarray(raw_values)
        if array.ndim == 3:
            class_index = 1 if array.shape[-1] > 1 else 0
            values = array[:, :, class_index]
        elif array.ndim == 2:
            values = array
        else:
            raise ValueError(f"Unsupported SHAP array shape: {array.shape}")

    expected = np.asarray(expected_value)
    if expected.ndim == 0 or expected.size == 1:
        base_value = float(expected.reshape(-1)[0])
    else:
        base_value = float(expected.reshape(-1)[1])
    return values, base_value


# -----------------------------------------------------------------------------
# Main application
# -----------------------------------------------------------------------------
def main() -> None:
    st.title("🏥 Diabetes Readmission Predictor")
    st.write(
        "An explainable machine-learning prototype that estimates whether a hospital "
        "encounter involving a patient with diabetes may be followed by readmission within 30 days."
    )
    st.caption(
        "Research/education prototype using historical US hospital encounters (1999–2008). "
        "It is not a medical diagnosis or a clinically validated decision-support system."
    )

    # Optional logo: missing image must never prevent the app from starting.
    if LOGO_PATH.exists():
        with st.sidebar:
            st.image(str(LOGO_PATH), use_container_width=True)

    try:
        pipeline, threshold, threshold_data, metadata, schema, raw_features = load_artifacts(str(APP_DIR))
    except Exception as error:
        show_startup_error(error)
        st.stop()

    expected_count = int(metadata.get("raw_input_feature_count", len(raw_features)))
    if len(raw_features) != expected_count:
        st.error(
            f"Artifact mismatch: metadata expects {expected_count} inputs, "
            f"but the schema provides {len(raw_features)}."
        )
        st.stop()

    initialize_widget_state(raw_features, schema)

    model_family = str(metadata.get("model_family", "Unknown"))
    with st.sidebar:
        st.header("Model information")
        st.write(f"**Model family:** {model_family}")
        st.metric("Development-selected threshold", f"{threshold:.2%}")
        st.caption("Threshold selected by maximizing F2 on grouped development out-of-fold predictions. F2 weights recall more heavily than precision.")
        st.markdown("---")
        st.subheader("Demo presets")
        st.caption("Illustrative synthetic form profiles for demonstrating the interface; not clinical guidance.")
        if st.button("Apply routine-discharge demo", use_container_width=True):
            profile = build_demo_profile("Routine-discharge demo", raw_features, schema)
            for field, value in profile.items():
                st.session_state[f"input_{field}"] = value
            st.session_state.pop("last_prediction", None)
            st.session_state["show_shap"] = False
            st.rerun()
        if st.button("Apply frequent-inpatient-use demo", use_container_width=True):
            profile = build_demo_profile("Frequent inpatient-use demo", raw_features, schema)
            for field, value in profile.items():
                st.session_state[f"input_{field}"] = value
            st.session_state.pop("last_prediction", None)
            st.session_state["show_shap"] = False
            st.rerun()
        st.markdown("---")
        st.caption("Do not enter names, medical-record numbers, or other directly identifying patient information.")

    missing_features = [field for field in raw_features if field not in schema]
    if missing_features:
        st.error(f"The app schema is missing required inputs: {missing_features}")
        st.stop()

    submitted, input_values = render_input_form(raw_features, schema)
    if submitted:
        input_frame = pd.DataFrame([{field: input_values[field] for field in raw_features}], columns=raw_features)
        try:
            probability_matrix = pipeline.predict_proba(input_frame)
            classes = list(pipeline.classes_)
            positive_index = classes.index(1)
            probability = float(probability_matrix[0, positive_index])
            predicted_positive = probability >= threshold
            st.session_state["last_prediction"] = {
                "input": input_frame,
                "probability": probability,
                "predicted_positive": bool(predicted_positive),
                "threshold": threshold,
            }
            st.session_state["show_shap"] = False
        except Exception as error:
            st.error("Prediction failed. Check that the input schema matches the saved model.")
            st.exception(error)

    prediction = st.session_state.get("last_prediction")
    if prediction is not None:
        st.markdown("## Prediction result")
        result_cols = st.columns(3)
        result_cols[0].metric("Model-estimated probability", f"{prediction['probability']:.2%}")
        result_cols[1].metric("Decision threshold", f"{prediction['threshold']:.2%}")
        result_cols[2].metric("Model classification", "Positive" if prediction["predicted_positive"] else "Negative")

        st.caption("The result below corresponds to the last submitted form values. Edit the form and click Predict again to refresh it.")

        if abs(prediction["probability"] - prediction["threshold"]) <= NEAR_THRESHOLD_MARGIN:
            st.info(
                "Near the decision threshold: this model estimate is within one percentage point of the "
                "F2-selected cutoff. Small changes in inputs may change the positive/negative label. "
                "This is a threshold-sensitivity note, not a clinical risk band."
            )

        if prediction["predicted_positive"]:
            st.warning(
                "The model classifies this encounter as positive for the 30-day readmission target "
                "at the development-selected threshold. This is a model output, not a clinical diagnosis."
            )
        else:
            st.success(
                "The model classifies this encounter as negative for the 30-day readmission target "
                "at the development-selected threshold. This does not guarantee that readmission will not occur."
            )

        context_cols = st.columns(2)
        context_cols[0].metric("Dataset reference positive rate", f"{REFERENCE_PREVALENCE:.1%}")
        context_cols[1].metric("F2-selected threshold", f"{threshold:.2%}")
        st.caption(
            "The approximately 11.1% reference rate describes the dataset-level positive-class prevalence, "
            "not this encounter's risk. The threshold is an F2-optimized classification operating point, "
            "not a probability calibration target. Probability calibration has not been established by "
            "scale_pos_weight=1.0 alone. We therefore show the binary operating decision rather than "
            "unvalidated low/medium/high clinical risk bands."
        )

        with st.expander("What does this result mean?", expanded=False):
            st.write(
                "The probability is produced by the trained model. The positive/negative label is assigned "
                "by comparing that probability with the threshold selected using development-set grouped "
                "out-of-fold predictions. Changing the threshold changes the classification, not the model's "
                "underlying probability output."
            )

        if st.button("Explain this prediction with SHAP", type="secondary"):
            st.session_state["show_shap"] = True

        if st.session_state.get("show_shap", False):
            st.markdown("### Why did the model make this prediction?")
            classifier = pipeline.named_steps.get("classifier")
            feature_engineer = pipeline.named_steps.get("feature_engineer")
            preprocessor = pipeline.named_steps.get("preprocessor")
            if classifier is None or feature_engineer is None or preprocessor is None:
                st.error("The saved pipeline does not contain the expected feature_engineer, preprocessor and classifier steps.")
            elif model_family not in {"XGBoost", "Random Forest"}:
                st.info(
                    "This app currently generates local TreeSHAP explanations for XGBoost and Random Forest. "
                    "A linear-model explanation requires a compatible saved SHAP background sample."
                )
            else:
                try:
                    import shap

                    with st.spinner("Calculating the local SHAP explanation..."):
                        raw_row = prediction["input"]
                        engineered_row = feature_engineer.transform(raw_row)
                        transformed = preprocessor.transform(engineered_row)
                        if hasattr(transformed, "toarray"):
                            transformed = transformed.toarray()
                        transformed = np.asarray(transformed, dtype=np.float32)
                        raw_shap_features = preprocessor.get_feature_names_out()
                        shap_feature_names = [
                            clean_shap_feature_name(name, transformed[0, index])
                            for index, name in enumerate(raw_shap_features)
                        ]

                        # TreeExplainer's default tree_path_dependent explanation uses
                        # the model's raw output (typically log-odds for binary XGBoost).
                        explainer = shap.TreeExplainer(classifier)
                        shap_raw = explainer.shap_values(transformed, check_additivity=False)
                        shap_values, base_value = normalize_binary_shap_values(
                            shap_raw, explainer.expected_value
                        )
                        if shap_values.shape != transformed.shape:
                            raise ValueError(
                                f"SHAP shape {shap_values.shape} does not match transformed data {transformed.shape}."
                            )

                        explanation = shap.Explanation(
                            values=shap_values[0],
                            base_values=base_value,
                            data=transformed[0],
                            feature_names=shap_feature_names,
                        )
                        # Clear any figures left by a previous rerun or SHAP click.
                        plt.close("all")
                        shap.plots.waterfall(explanation, max_display=15, show=False)
                        fig = plt.gcf()
                        fig.tight_layout()
                        st.pyplot(fig, clear_figure=True)
                        plt.close(fig)
                    st.caption(
                        "SHAP contributions are shown on the model's raw output scale (typically log-odds "
                        "for binary XGBoost), not as percentage-point changes in readmission probability."
                    )
                except Exception as error:
                    plt.close("all")
                    st.error("The local SHAP explanation could not be generated for this encounter.")
                    st.exception(error)

        st.markdown("### Global model explanation")
        if GLOBAL_SHAP_PATH.exists():
            st.image(
                str(GLOBAL_SHAP_PATH),
                caption="Global mean absolute SHAP importance from the model-development analysis.",
                use_container_width=True,
            )
        else:
            st.info("Global SHAP figure not found. Add model_figures/shap_global_importance.png as assets/shap_global_importance.png.")

    st.markdown("---")
    st.markdown("### About this prototype")
    st.write(
        "This application was developed for an academic machine-learning project using historical "
        "US hospital encounter data from 1999–2008. The model has not been clinically validated, "
        "and its probability calibration has not been established here. It must not be used to "
        "diagnose, treat, discharge, or make decisions about real patients."
    )
    st.caption(
        f"Model: {model_family} · Positive class: readmitted within 30 days · "
        f"Threshold: {threshold:.5f} · Inputs: {len(raw_features)}"
    )


if __name__ == "__main__":
    main()
