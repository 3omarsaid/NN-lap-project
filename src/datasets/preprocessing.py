from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class Preprocessor:
    """Feature/target scaling that can only be fitted on a training partition."""

    scale_target: bool = False

    def __post_init__(self) -> None:
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler() if self.scale_target else None
        self.is_fitted = False

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> "Preprocessor":
        self.feature_scaler.fit(np.asarray(x_train))
        if self.target_scaler is not None:
            if y_train is None:
                raise ValueError("y_train is required when target scaling is enabled")
            self.target_scaler.fit(np.asarray(y_train).reshape(-1, 1))
        self.is_fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.feature_scaler.transform(np.asarray(x)).astype(np.float32)

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        self._check_fitted()
        values = np.asarray(y).reshape(-1, 1)
        if self.target_scaler is None:
            return values.astype(np.float32)
        return self.target_scaler.transform(values).astype(np.float32)

    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        self._check_fitted()
        values = np.asarray(y).reshape(-1, 1)
        if self.target_scaler is None:
            return values
        return self.target_scaler.inverse_transform(values)

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor.fit must be called on training data first")


@dataclass(frozen=True)
class PreprocessingSummary:
    """Transparent summary of train-only preprocessing steps for Glass-Box UI inspection."""

    raw_feature_count: int
    encoded_feature_count: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    missing_values_found: int
    encoded_feature_names: list[str]
    steps: list[str]
    fitted_on_rows: int


class TabularPreprocessor:
    """Leakage-free mixed-type preprocessor (numeric + categorical) fitted on Train only."""

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
        scale_target: bool = False,
    ) -> None:
        self.numeric_cols = list(numeric_cols) if numeric_cols is not None else None
        self.categorical_cols = list(categorical_cols) if categorical_cols is not None else None
        self.scale_target = scale_target

        self.num_imputer = SimpleImputer(strategy="median")
        self.feature_scaler = StandardScaler()
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.target_scaler = StandardScaler() if scale_target else None

        self.is_fitted = False
        self.raw_columns: list[str] = []
        self.encoded_feature_names: list[str] = []
        self.summary: PreprocessingSummary | None = None

    def fit(
        self,
        x_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray | None = None,
    ) -> "TabularPreprocessor":
        df = self._to_dataframe(x_train)
        self.raw_columns = list(df.columns)

        if self.numeric_cols is None or self.categorical_cols is None:
            detected_num = df.select_dtypes(include=[np.number]).columns.tolist()
            detected_cat = [c for c in df.columns if c not in detected_num]
            if self.numeric_cols is None:
                self.numeric_cols = detected_num
            if self.categorical_cols is None:
                self.categorical_cols = detected_cat

        missing_count = int(df.isna().sum().sum())
        encoded_names: list[str] = []
        steps: list[str] = []

        if self.numeric_cols:
            num_imputed = self.num_imputer.fit_transform(df[self.numeric_cols])
            self.feature_scaler.fit(num_imputed)
            encoded_names.extend(self.numeric_cols)
            steps.append(
                f"Numeric ({len(self.numeric_cols)} cols): "
                "Median Imputation -> StandardScaler (fit on Train)"
            )

        if self.categorical_cols:
            cat_raw = df[self.categorical_cols].astype(object)
            cat_imputed = self.cat_imputer.fit_transform(cat_raw)
            self.cat_encoder.fit(cat_imputed)
            encoded_names.extend(
                self.cat_encoder.get_feature_names_out(self.categorical_cols).tolist()
            )
            steps.append(
                f"Categorical ({len(self.categorical_cols)} cols): "
                "Mode Imputation -> OneHotEncoder (fit on Train)"
            )

        if self.target_scaler is not None:
            if y_train is None:
                raise ValueError("y_train is required when target scaling is enabled")
            self.target_scaler.fit(np.asarray(y_train).reshape(-1, 1))
            steps.append("Target: StandardScaler (fit on Train, inverse-transformed for metrics)")

        self.encoded_feature_names = encoded_names
        self.is_fitted = True
        self.summary = PreprocessingSummary(
            raw_feature_count=len(self.raw_columns),
            encoded_feature_count=len(encoded_names),
            numeric_columns=list(self.numeric_cols),
            categorical_columns=list(self.categorical_cols),
            missing_values_found=missing_count,
            encoded_feature_names=encoded_names,
            steps=steps,
            fitted_on_rows=len(df),
        )
        return self

    def transform(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        self._check_fitted()
        df = self._to_dataframe(x, expected_cols=self.raw_columns)
        parts: list[np.ndarray] = []
        if self.numeric_cols:
            num_vals = self.num_imputer.transform(df[self.numeric_cols])
            parts.append(self.feature_scaler.transform(num_vals))
        if self.categorical_cols:
            cat_raw = df[self.categorical_cols].astype(object)
            cat_vals = self.cat_imputer.transform(cat_raw)
            parts.append(self.cat_encoder.transform(cat_vals))
        if not parts:
            return np.empty((len(df), 0), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)

    def transform_single(self, row: dict[str, Any]) -> np.ndarray:
        """Transform a single raw feature dictionary into a (1, encoded_dim) float32 array."""
        self._check_fitted()
        ordered = {col: [row.get(col, np.nan)] for col in self.raw_columns}
        return self.transform(pd.DataFrame(ordered))

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        self._check_fitted()
        values = np.asarray(y).reshape(-1, 1)
        if self.target_scaler is None:
            return values.astype(np.float32)
        return self.target_scaler.transform(values).astype(np.float32)

    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        self._check_fitted()
        values = np.asarray(y).reshape(-1, 1)
        if self.target_scaler is None:
            return values
        return self.target_scaler.inverse_transform(values)

    def _to_dataframe(
        self, x: pd.DataFrame | np.ndarray, expected_cols: list[str] | None = None
    ) -> pd.DataFrame:
        if isinstance(x, pd.DataFrame):
            df = x.copy()
            if expected_cols is not None:
                df = df[expected_cols]
            return df
        arr = np.asarray(x)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        cols = (
            expected_cols if expected_cols is not None else [f"f_{i}" for i in range(arr.shape[1])]
        )
        return pd.DataFrame(arr, columns=cols)

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor.fit must be called on training data first")
