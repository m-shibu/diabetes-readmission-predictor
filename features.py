"""Reusable, deployment-safe feature engineering for the CSE431 readmission project.

Keep this file beside app.py in the Streamlit deployment repository. The saved
scikit-learn pipeline references this module as ``features.ClinicalFeatureEngineer``.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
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
