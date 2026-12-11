"""Reusable, deployment-safe feature engineering for the CSE431 readmission project.

Keep this file beside app.py in the Streamlit deployment repository. The saved
scikit-learn pipeline references this module as ``features.ClinicalFeatureEngineer`` and the
saved probability calibrator references it as ``features.RiskCalibrator``.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

MEDICATION_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]
CONSTANT_MEDICATION_COLUMNS = {"examide", "citoglipton"}
ENGINEERABLE_MEDICATION_COLUMNS = [
    c for c in MEDICATION_COLUMNS if c not in CONSTANT_MEDICATION_COLUMNS
]

AGE_MIDPOINTS = {
    "[0-10)": 5.0,
    "[10-20)": 15.0,
    "[20-30)": 25.0,
    "[30-40)": 35.0,
    "[40-50)": 45.0,
    "[50-60)": 55.0,
    "[60-70)": 65.0,
    "[70-80)": 75.0,
    "[80-90)": 85.0,
    "[90-100)": 95.0,
}


def _icd9_chapter(value):
    """Map an ICD-9-CM diagnosis code to a broad, readable chapter label."""
    if pd.isna(value):
        return np.nan
    code = str(value).strip().upper()
    if not code or code in {"?", "NAN", "NONE", "NULL"}:
        return np.nan
    if code.startswith("V"):
        return "V-codes: supplementary factors"
    if code.startswith("E"):
        return "E-codes: external causes"
    match = re.match(r"^(\d{3})", code)
    if not match:
        return "Unknown/other"
    number = int(match.group(1))
    ranges = [
        (1, 139, "001-139: infectious and parasitic"),
        (140, 239, "140-239: neoplasms"),
        (240, 279, "240-279: endocrine/metabolic"),
        (280, 289, "280-289: blood disorders"),
        (290, 319, "290-319: mental disorders"),
        (320, 389, "320-389: nervous/sense organs"),
        (390, 459, "390-459: circulatory"),
        (460, 519, "460-519: respiratory"),
        (520, 579, "520-579: digestive"),
        (580, 629, "580-629: genitourinary"),
        (630, 679, "630-679: pregnancy/childbirth"),
        (680, 709, "680-709: skin"),
        (710, 739, "710-739: musculoskeletal"),
        (740, 759, "740-759: congenital"),
        (760, 779, "760-779: perinatal"),
        (780, 799, "780-799: symptoms/signs"),
        (800, 999, "800-999: injury/poisoning"),
    ]
    for low, high, label in ranges:
        if low <= number <= high:
            return label
    return "Unknown/other"


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic, row-wise clinical feature engineering.

    Input must be a pandas DataFrame with the same raw feature columns used at
    fit time. All transformations are row-wise and do not learn statistics from
    the data. Imputation, encoding, scaling, and rare-category grouping belong
    in the downstream sklearn preprocessing pipeline.
    """

    def __init__(
        self,
        add_age_midpoint: bool = True,
        drop_original_age: bool = True,
        add_prior_total_visits: bool = True,
        add_medications_per_day: bool = True,
        add_labs_per_day: bool = True,
        add_medication_change_count: bool = True,
        add_icd9_chapters: bool = True,
        drop_raw_diagnoses: bool = False,
    ):
        self.add_age_midpoint = add_age_midpoint
        self.drop_original_age = drop_original_age
        self.add_prior_total_visits = add_prior_total_visits
        self.add_medications_per_day = add_medications_per_day
        self.add_labs_per_day = add_labs_per_day
        self.add_medication_change_count = add_medication_change_count
        self.add_icd9_chapters = add_icd9_chapters
        self.drop_raw_diagnoses = drop_raw_diagnoses

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "ClinicalFeatureEngineer expects a pandas DataFrame so the "
                "training and Streamlit input schemas remain explicit."
            )
        if X.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate column names.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def _output_columns(self, input_columns: Iterable[str]):
        columns = list(input_columns)
        result = list(columns)
        if self.add_age_midpoint and "age" in columns:
            if self.drop_original_age and "age" in result:
                result.remove("age")
            result.append("age_midpoint")
        if self.add_prior_total_visits and all(
            c in columns for c in ("number_inpatient", "number_outpatient", "number_emergency")
        ):
            result.append("prior_total_visits")
        if self.add_medications_per_day and all(
            c in columns for c in ("num_medications", "time_in_hospital")
        ):
            result.append("medications_per_day")
        if self.add_labs_per_day and all(
            c in columns for c in ("num_lab_procedures", "time_in_hospital")
        ):
            result.append("labs_per_day")
        present_meds = [c for c in ENGINEERABLE_MEDICATION_COLUMNS if c in columns]
        if self.add_medication_change_count and len(present_meds) == len(ENGINEERABLE_MEDICATION_COLUMNS):
            result.append("medication_change_count")
        if self.add_icd9_chapters:
            for c in ("diag_1", "diag_2", "diag_3"):
                if c in columns:
                    if self.drop_raw_diagnoses and c in result:
                        result.remove(c)
                    result.append(f"{c}_chapter")
        return result

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ClinicalFeatureEngineer.transform expects a pandas DataFrame.")
        expected = list(self.feature_names_in_)
        missing = [c for c in expected if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required raw input columns: {missing}")
        # Ignore extra fields and restore the exact fitted input order.
        out = X.loc[:, expected].copy()

        if self.add_age_midpoint and "age" in out.columns:
            out["age_midpoint"] = out["age"].map(AGE_MIDPOINTS).astype("float64")
            if self.drop_original_age:
                out = out.drop(columns=["age"])

        visit_cols = ["number_inpatient", "number_outpatient", "number_emergency"]
        if self.add_prior_total_visits and all(c in out.columns for c in visit_cols):
            visit_values = out[visit_cols].apply(pd.to_numeric, errors="coerce")
            out["prior_total_visits"] = visit_values.sum(axis=1, min_count=1)

        if "time_in_hospital" in out.columns:
            stay = pd.to_numeric(out["time_in_hospital"], errors="coerce")
            if self.add_medications_per_day and "num_medications" in out.columns:
                meds = pd.to_numeric(out["num_medications"], errors="coerce")
                out["medications_per_day"] = np.where(stay > 0, meds / stay, np.nan)
            if self.add_labs_per_day and "num_lab_procedures" in out.columns:
                labs = pd.to_numeric(out["num_lab_procedures"], errors="coerce")
                out["labs_per_day"] = np.where(stay > 0, labs / stay, np.nan)

        present_meds = [c for c in ENGINEERABLE_MEDICATION_COLUMNS if c in out.columns]
        if self.add_medication_change_count and len(present_meds) == len(ENGINEERABLE_MEDICATION_COLUMNS):
            medication_values = out[present_meds].astype("string").fillna("")
            out["medication_change_count"] = medication_values.isin(["Up", "Down"]).sum(axis=1)

        if self.add_icd9_chapters:
            for c in ("diag_1", "diag_2", "diag_3"):
                if c in out.columns:
                    out[f"{c}_chapter"] = out[c].map(_icd9_chapter).astype("object")
                    if self.drop_raw_diagnoses:
                        out = out.drop(columns=[c])

        # Reorder output deterministically so the same module is used in app.py.
        expected_output = self._output_columns(expected)
        return out.loc[:, expected_output]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        columns = list(self.feature_names_in_) if input_features is None else list(input_features)
        if columns != list(self.feature_names_in_):
            raise ValueError("input_features must match the columns used in fit().")
        return np.asarray(self._output_columns(columns), dtype=object)


# ---------------------------------------------------------------------------
# Shared presentation labels for local and global SHAP explanations.
# This helper is intentionally in the same importable module as the fitted
# transformer so both Colab and Streamlit use exactly the same label logic.
# ---------------------------------------------------------------------------
SHAP_FRIENDLY_RAW_LABELS = {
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
    "insulin": "Insulin treatment",
    "change": "Diabetes medication regimen changed",
    "diabetesMed": "Diabetes medication prescribed",
}

SHAP_ENGINEERED_LABELS = {
    "age_midpoint": "Approximate age (age-band midpoint)",
    "prior_total_visits": "Total previous-year healthcare visits",
    "medications_per_day": "Medications per hospital day",
    "labs_per_day": "Laboratory procedures per hospital day",
    "medication_change_count": "Number of diabetes medications changed",
    "diag_1_chapter": "Primary diagnosis chapter",
    "diag_2_chapter": "Secondary diagnosis chapter",
    "diag_3_chapter": "Tertiary diagnosis chapter",
}

ADMIN_CATEGORY_LABELS = {
    "discharge_disposition_id": {
        "discharged/transferred to snf": "Discharged/transferred to a skilled nursing facility (SNF)",
        "discharged to snf": "Discharged to a skilled nursing facility (SNF)",
        "discharged/transferred to another rehab fac including rehab units of a hospital": (
            "Transferred to another rehabilitation facility (including hospital rehabilitation units)"
        ),
        "discharged/transferred to another rehab facility including rehab units of a hospital": (
            "Transferred to another rehabilitation facility (including hospital rehabilitation units)"
        ),
    }
}


def format_admin_category_label(field: str, value: object) -> str:
    """Expand abbreviated administrative mapping labels without changing model values."""
    text = str(value).strip()
    normalized = re.sub(r"\s+", " ", text.lower())
    field_labels = ADMIN_CATEGORY_LABELS.get(field, {})
    if normalized in field_labels:
        return field_labels[normalized]
    # Preserve standard abbreviations such as SNF in any otherwise unmapped label.
    text = re.sub(r"\bsnf\b", "skilled nursing facility (SNF)", text, flags=re.IGNORECASE)
    text = re.sub(r"\brehab fac\b", "rehabilitation facility", text, flags=re.IGNORECASE)
    text = re.sub(r"\brehab units\b", "rehabilitation units", text, flags=re.IGNORECASE)
    return text.replace("_", " ").strip().capitalize()


def clean_shap_feature_name(name: object, encoded_value: float | None = None) -> str:
    """Convert transformed pipeline feature names to consistent human-readable labels.

    If encoded_value is supplied for a local one-hot feature, annotate whether
    that category was selected for the explained encounter. Global SHAP charts
    omit this annotation because they summarize many encounters.
    """
    text = str(name)
    if "__" in text:
        text = text.split("__", 1)[1]

    if text.startswith("missingindicator_"):
        return "Missing-value flag: " + clean_shap_feature_name(text[len("missingindicator_"):])

    if text in SHAP_ENGINEERED_LABELS:
        return SHAP_ENGINEERED_LABELS[text]

    for diag_col in ("diag_1_chapter", "diag_2_chapter", "diag_3_chapter"):
        if text.startswith(diag_col + "_"):
            chapter = text[len(diag_col) + 1:]
            if chapter == "infrequent_sklearn":
                chapter = "Other (rare categories grouped)"
            return f"{SHAP_ENGINEERED_LABELS[diag_col]}: {chapter}"

    for raw_field in sorted(SHAP_FRIENDLY_RAW_LABELS, key=len, reverse=True):
        friendly = SHAP_FRIENDLY_RAW_LABELS[raw_field]
        if text == raw_field:
            return friendly
        prefix = raw_field + "_"
        if text.startswith(prefix):
            category = text[len(prefix):]
            if category == "infrequent_sklearn":
                # OneHotEncoder(min_frequency=...) pools rare categories under this name.
                category_label = "Other (rare categories grouped)"
            elif raw_field in ADMIN_CATEGORY_LABELS or raw_field in {
                "admission_type_id", "admission_source_id"
            }:
                category_label = format_admin_category_label(raw_field, category)
            elif raw_field == "change":
                category_label = {
                    "Ch": "Changed during encounter (Ch)",
                    "No": "No change recorded (No)",
                }.get(category, category)
            elif raw_field == "A1Cresult":
                category_label = {
                    "None": "Not measured (None)", "Norm": "Normal (Norm)",
                    ">7": "Above 7 (dataset category >7)", ">8": "Above 8 (dataset category >8)",
                }.get(category, category)
            elif raw_field == "max_glu_serum":
                category_label = {
                    "None": "Not measured (None)", "Norm": "Normal (Norm)",
                    ">200": "Above 200 (dataset category >200)", ">300": "Above 300 (dataset category >300)",
                }.get(category, category)
            elif raw_field == "insulin":
                category_label = {
                    "No": "No insulin prescribed (No)",
                    "Steady": "Insulin dose unchanged (Steady)",
                    "Up": "Insulin dose increased (Up)",
                    "Down": "Insulin dose decreased (Down)",
                }.get(category, category)
            elif raw_field == "diabetesMed":
                category_label = {
                    "Yes": "Diabetes medication prescribed (Yes)",
                    "No": "No diabetes medication prescribed (No)",
                }.get(category, category)
            else:
                category_label = category.replace("_", " ").strip()

            if encoded_value is not None:
                state = "selected" if float(encoded_value) >= 0.5 else "not selected"
                return f"{friendly}: {category_label} ({state})"
            return f"{friendly}: {category_label}"

    if text.endswith("_chapter"):
        diagnosis = text.replace("_chapter", "").replace("diag_", "Diagnosis ")
        return f"{diagnosis.title()} chapter"
    return text.replace("_", " ").strip().capitalize()


# ---------------------------------------------------------------------------
# Grouping transformed (one-hot) SHAP columns back to the feature they came from.
# ---------------------------------------------------------------------------
def shap_source_feature(name: object, engineered_columns: Iterable[str]) -> str:
    """Return the engineered column that a transformed pipeline column came from.

    ``categorical__discharge_disposition_id_Discharged to home`` and
    ``categorical__discharge_disposition_id_infrequent_sklearn`` both map to
    ``discharge_disposition_id``; ``numeric__missingindicator_x`` maps to ``x``.
    """
    text = str(name)
    if "__" in text:
        text = text.split("__", 1)[1]
    if text.startswith("missingindicator_"):
        text = text[len("missingindicator_"):]
    columns = list(engineered_columns)
    if text in columns:
        return text
    # Longest prefix first so ``diag_1_chapter`` wins over ``diag_1``.
    for column in sorted(columns, key=len, reverse=True):
        if text.startswith(column + "_"):
            return column
    return text


def friendly_source_label(column: object) -> str:
    """Readable label for an engineered column (used for grouped SHAP charts)."""
    column = str(column)
    if column in SHAP_ENGINEERED_LABELS:
        return SHAP_ENGINEERED_LABELS[column]
    if column in SHAP_FRIENDLY_RAW_LABELS:
        return SHAP_FRIENDLY_RAW_LABELS[column]
    return column.replace("_", " ").strip().capitalize()


# ---------------------------------------------------------------------------
# Probability calibration. Fitted on development out-of-fold probabilities only.
# ---------------------------------------------------------------------------
class RiskCalibrator(BaseEstimator):
    """Monotone map from a model's raw score to a calibrated readmission probability.

    method="identity": no change. method="sigmoid": Platt scaling (logistic
    regression on the logit of the raw probability). method="isotonic": isotonic
    regression. The decision threshold is still applied to the RAW score; this
    object only produces the probability that is displayed as a risk.
    """

    def __init__(self, method: str = "sigmoid"):
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
        return np.log(p / (1.0 - p))

    def fit(self, probabilities, y):
        probabilities = np.asarray(probabilities, dtype="float64")
        y = np.asarray(y).astype(int)
        if self.method == "identity":
            self.model_ = None
        elif self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(
                self._logit(probabilities).reshape(-1, 1), y
            )
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip"
            ).fit(probabilities, y)
        else:
            raise ValueError("method must be 'identity', 'sigmoid' or 'isotonic'")
        self.is_fitted_ = True
        return self

    def predict(self, probabilities):
        check_is_fitted(self, "is_fitted_")
        probabilities = np.asarray(probabilities, dtype="float64")
        if self.method == "identity":
            return probabilities
        if self.method == "sigmoid":
            return self.model_.predict_proba(self._logit(probabilities).reshape(-1, 1))[:, 1]
        return self.model_.predict(probabilities)
