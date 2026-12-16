from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocessing import TabularPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "tabular"
_COMMON_TARGETS = ("target", "label", "class", "y", "mpg", "species", "charges")


@dataclass(frozen=True)
class TabularData:
    x: pd.DataFrame
    y: np.ndarray
    task: str
    name: str
    class_names: list[str] | None = None
    feature_names: list[str] | None = None
    missing_values: int = 0


@dataclass(frozen=True)
class TabularSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    preprocessor: TabularPreprocessor
    raw_test_df: pd.DataFrame
    split_counts: dict[str, int]


def list_tabular_datasets() -> list[Path]:
    """Return sorted CSV files found in data/tabular/."""
    if not DATA_DIR.exists():
        return []
    return sorted(DATA_DIR.glob("*.csv"))


def _infer_target_col(df: pd.DataFrame) -> str:
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in _COMMON_TARGETS:
        if candidate in lower_map:
            return lower_map[candidate]
    return str(df.columns[-1])


def load_tabular_csv(
    source: str | Path | IO[bytes] | IO[str] | pd.DataFrame,
    target_col: str | None = None,
    task: str = "auto",
    name: str | None = None,
) -> TabularData:
    """Load any CSV dataset into a generic TabularData container."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
        resolved_name = name or "Custom CSV"
    else:
        if isinstance(source, (str, Path)) and not Path(source).exists():
            candidate = DATA_DIR / f"{str(source).removesuffix('.csv')}.csv"
            if candidate.exists():
                source = candidate
        df = pd.read_csv(source)
        resolved_name = name or (
            Path(source).stem if isinstance(source, (str, Path)) else "Uploaded CSV"
        )

    chosen_target = target_col or _infer_target_col(df)
    if chosen_target not in df.columns:
        raise ValueError(f"Target column '{chosen_target}' not in {list(df.columns)}")

    df = df.dropna(subset=[chosen_target]).reset_index(drop=True)
    x_df = df.drop(columns=[chosen_target])
    raw_y = df[chosen_target]

    resolved_task = task
    if resolved_task == "auto":
        is_num = pd.api.types.is_numeric_dtype(raw_y)
        resolved_task = "classification" if (not is_num or raw_y.nunique() <= 15) else "regression"

    class_names: list[str] | None = None
    if resolved_task == "classification":
        if pd.api.types.is_numeric_dtype(raw_y):
            uniques = sorted(raw_y.unique().tolist())
            mapping = {v: i for i, v in enumerate(uniques)}
            y = raw_y.map(mapping).to_numpy(dtype=np.int64)
            class_names = [str(v) for v in uniques]
        else:
            codes, uniques = pd.factorize(raw_y.astype(str), sort=True)
            y = codes.astype(np.int64)
            class_names = [str(v) for v in uniques]
    else:
        y = raw_y.to_numpy(dtype=np.float32)

    return TabularData(
        x=x_df,
        y=y,
        task=resolved_task,
        name=resolved_name,
        class_names=class_names,
        feature_names=list(x_df.columns),
        missing_values=int(x_df.isna().sum().sum()),
    )


def split_tabular_data(data: TabularData, seed: int = 42) -> TabularSplit:
    """Split 70/15/15 and fit TabularPreprocessor strictly on the training split."""
    can_stratify = data.task == "classification" and int(np.bincount(data.y).min()) >= 4
    stratify = data.y if can_stratify else None
    x_train, x_hold, y_train, y_hold = train_test_split(
        data.x, data.y, test_size=0.30, random_state=seed, stratify=stratify
    )
    hold_stratify = y_hold if (can_stratify and int(np.bincount(y_hold).min()) >= 2) else None
    x_val, x_test, y_val, y_test = train_test_split(
        x_hold, y_hold, test_size=0.50, random_state=seed, stratify=hold_stratify
    )

    preprocessor = TabularPreprocessor(scale_target=data.task == "regression").fit(x_train, y_train)
    raw_test_df = (
        x_test.reset_index(drop=True)
        if isinstance(x_test, pd.DataFrame)
        else pd.DataFrame(x_test, columns=data.feature_names)
    )
    return TabularSplit(
        x_train=preprocessor.transform(x_train),
        y_train=preprocessor.transform_target(y_train) if data.task == "regression" else y_train,
        x_val=preprocessor.transform(x_val),
        y_val=preprocessor.transform_target(y_val) if data.task == "regression" else y_val,
        x_test=preprocessor.transform(x_test),
        y_test=preprocessor.transform_target(y_test) if data.task == "regression" else y_test,
        preprocessor=preprocessor,
        raw_test_df=raw_test_df,
        split_counts={
            "train": len(x_train),
            "val": len(x_val),
            "test": len(x_test),
            "total": len(data.y),
        },
    )
