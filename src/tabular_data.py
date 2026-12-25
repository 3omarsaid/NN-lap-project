# === Member 1: Tabular Data & Leakage-Free Preprocessing ===
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABULAR_DIR = PROJECT_ROOT / "data" / "tabular"
_COMMON_TARGETS = (
    "target",
    "label",
    "class",
    "y",
    "mpg",
    "species",
    "charges",
    "passed",
    "survived",
)


@dataclass(frozen=True)
class TabularBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    input_dim: int
    output_dim: int
    task: str
    class_names: list[str] | None
    n_samples: int
    target_col: str
    dropped_cols: list[str]
    split_counts: dict[str, int]
    test_raw_df: pd.DataFrame
    test_x: np.ndarray
    test_y: np.ndarray


def list_tabular_datasets() -> list[Path]:
    """Return sorted CSV files found in data/tabular/."""
    return sorted(TABULAR_DIR.glob("*.csv")) if TABULAR_DIR.exists() else []


def read_tabular_df(source: str | Path | bytes) -> pd.DataFrame:
    """Read a CSV from disk path or raw bytes (safe across Streamlit reruns)."""
    if isinstance(source, (bytes, bytearray)):
        return pd.read_csv(io.BytesIO(source))
    return pd.read_csv(source)


def suggest_target_col(df: pd.DataFrame) -> str:
    """Suggest a target column by common names, falling back to the last column."""
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in _COMMON_TARGETS:
        if candidate in lower_map:
            return lower_map[candidate]
    return str(df.columns[-1])


def suggest_task(series: pd.Series) -> str:
    """Suggest classification vs regression based on dtype and cardinality."""
    is_num = pd.api.types.is_numeric_dtype(series)
    return "classification" if (not is_num or series.nunique() <= 15) else "regression"


def suggest_drop_cols(df: pd.DataFrame, target_col: str) -> list[str]:
    """Suggest likely ID or high-cardinality free-text columns to exclude."""
    drops: list[str] = []
    n_rows = len(df)
    for col in df.columns:
        if col == target_col:
            continue
        low = col.lower()
        is_id_name = low == "id" or low.endswith("_id") or low.startswith("id_")
        is_num = pd.api.types.is_numeric_dtype(df[col])
        high_card_text = (
            not is_num and n_rows > 20 and (df[col].nunique(dropna=True) / n_rows) >= 0.90
        )
        if is_id_name or high_card_text:
            drops.append(col)
    return drops


def prepare_tabular_bundle(
    df: pd.DataFrame,
    target_col: str,
    task: str,
    drop_cols: list[str] | None = None,
    batch_size: int = 32,
    val_test_ratio: float = 0.30,
    seed: int = 42,
) -> TabularBundle:
    """Split 3-way and fit preprocessing strictly on the training split (no leakage)."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    clean_df = df.dropna(subset=[target_col]).reset_index(drop=True)
    if len(clean_df) < 10:
        raise ValueError(
            f"Need at least 10 valid rows after dropping NaN targets, got {len(clean_df)}."
        )

    user_drops = [c for c in (drop_cols or []) if c in clean_df.columns and c != target_col]
    raw_x = clean_df.drop(columns=[target_col, *user_drops])
    all_nan_cols = [c for c in raw_x.columns if raw_x[c].isna().all()]
    raw_x = raw_x.drop(columns=all_nan_cols)
    dropped = user_drops + all_nan_cols
    if raw_x.shape[1] == 0:
        raise ValueError("No feature columns remain after dropping selected/empty columns.")

    raw_y = clean_df[target_col]
    if task == "classification":
        codes, uniques = pd.factorize(raw_y.astype(str), sort=True)
        if len(uniques) < 2:
            raise ValueError("Classification requires at least 2 unique target classes.")
        y = codes.astype(np.int64)
        class_names: list[str] | None = [str(u) for u in uniques]
        output_dim = len(class_names)
        y_dtype = torch.long
    else:
        numeric_y = pd.to_numeric(raw_y, errors="coerce")
        if numeric_y.isna().any():
            raise ValueError("Regression target must contain numeric values only.")
        y = numeric_y.to_numpy(dtype=np.float32)
        class_names = None
        output_dim = 1
        y_dtype = torch.float32

    stratify = y if task == "classification" and np.bincount(y).min() >= 2 else None
    x_train_df, x_temp_df, y_train, y_temp = train_test_split(
        raw_x, y, test_size=val_test_ratio, random_state=seed, stratify=stratify
    )
    stratify_temp = y_temp if task == "classification" and np.bincount(y_temp).min() >= 2 else None
    x_val_df, x_test_df, y_val, y_test = train_test_split(
        x_temp_df, y_temp, test_size=0.50, random_state=seed, stratify=stratify_temp
    )

    num_cols = list(x_train_df.select_dtypes(include="number").columns)
    cat_cols = [c for c in x_train_df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers)
    x_train = preprocessor.fit_transform(x_train_df).astype(np.float32)
    x_val = preprocessor.transform(x_val_df).astype(np.float32)
    x_test = preprocessor.transform(x_test_df).astype(np.float32)

    def _make_loader(x_arr: np.ndarray, y_arr: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.tensor(x_arr, dtype=torch.float32),
            torch.tensor(y_arr, dtype=y_dtype),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return TabularBundle(
        train_loader=_make_loader(x_train, y_train, shuffle=True),
        val_loader=_make_loader(x_val, y_val, shuffle=False),
        test_loader=_make_loader(x_test, y_test, shuffle=False),
        input_dim=int(x_train.shape[1]),
        output_dim=output_dim,
        task=task,
        class_names=class_names,
        n_samples=len(clean_df),
        target_col=target_col,
        dropped_cols=dropped,
        split_counts={"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        test_raw_df=x_test_df.reset_index(drop=True),
        test_x=x_test,
        test_y=y_test,
    )
