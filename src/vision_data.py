# === Member 2: Vision Pipeline & Data Augmentation ===
from __future__ import annotations

import hashlib
import io
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VISION_DIR = PROJECT_ROOT / "data" / "vision"
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_SPLIT_DIRS = {"train", "test", "val", "valid", "validation"}


@dataclass(frozen=True)
class VisionBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    num_classes: int
    class_names: list[str]
    in_channels: int
    image_size: int
    n_samples: int
    split_counts: dict[str, int]
    test_paths: list[Path]
    test_labels: list[int]
    eval_transform: Any
    augmentation: str


def list_vision_datasets() -> list[Path]:
    """Return sorted image dataset folders in data/vision/."""
    if not VISION_DIR.exists():
        return []
    return [d for d in sorted(VISION_DIR.iterdir()) if d.is_dir()]


def extract_vision_zip(raw_bytes: bytes) -> Path:
    """Safely extract an uploaded vision .zip dataset into a cached temp folder."""
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    dest = Path(tempfile.gettempdir()) / "dl_poc_vision" / digest
    if dest.exists() and any(dest.iterdir()):
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir() or "__MACOSX" in member.filename:
                continue
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe path detected inside zip archive: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as out:
                out.write(src.read())
    return dest


def resolve_vision_root(folder: Path) -> Path:
    """Unwrap single wrapper folders and Kaggle-style train/test/val layouts."""
    current = folder
    for _ in range(3):
        subdirs = [d for d in current.iterdir() if d.is_dir() and d.name != "__MACOSX"]
        if len(subdirs) == 1:
            current = subdirs[0]
            continue
        lower_map = {d.name.lower(): d for d in subdirs}
        if "train" in lower_map and all(d.name.lower() in _SPLIT_DIRS for d in subdirs):
            train_dir = lower_map["train"]
            train_classes = [d for d in train_dir.iterdir() if d.is_dir()]
            if len(train_classes) >= 2:
                return train_dir
        break
    return current


def inspect_vision_folder(folder: str | Path) -> dict[str, Any]:
    """Validate class subfolders and return detected class image counts."""
    root = resolve_vision_root(Path(folder))
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Vision folder not found: {root}")

    class_counts: dict[str, int] = {}
    for subdir in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not subdir.is_dir() or subdir.name == "__MACOSX":
            continue
        count = sum(
            1
            for f in subdir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
        )
        if count > 0:
            class_counts[subdir.name] = count

    if len(class_counts) < 2:
        raise ValueError(
            "Expected at least 2 non-empty class folders with images "
            f"({', '.join(sorted(SUPPORTED_EXTS))})."
        )
    return {"root": root, "class_counts": class_counts, "total_images": sum(class_counts.values())}


def _build_transforms(image_size: int, augmentation: str) -> tuple[Any, Any]:
    base = [transforms.Resize((image_size, image_size))]
    norm = [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    aug_ops: list[Any] = []
    if augmentation == "Horizontal Flip":
        aug_ops.append(transforms.RandomHorizontalFlip())
    elif augmentation == "Flip + Rotation":
        aug_ops.extend([transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)])
    return transforms.Compose(base + aug_ops + norm), transforms.Compose(base + norm)


def load_vision_bundle(
    folder: str | Path,
    image_size: int = 32,
    batch_size: int = 32,
    augmentation: str = "None",
    val_test_ratio: float = 0.30,
    seed: int = 42,
) -> VisionBundle:
    """Load an ImageFolder dataset and split into train/val/test DataLoaders."""
    info = inspect_vision_folder(folder)
    root: Path = info["root"]
    train_tf, eval_tf = _build_transforms(image_size, augmentation)

    train_ds = datasets.ImageFolder(str(root), transform=train_tf)
    eval_ds = datasets.ImageFolder(str(root), transform=eval_tf)
    targets = np.array(train_ds.targets)
    indices = np.arange(len(targets))

    stratify = targets if np.bincount(targets).min() >= 2 else None
    train_idx, temp_idx = train_test_split(
        indices, test_size=val_test_ratio, random_state=seed, stratify=stratify
    )
    temp_targets = targets[temp_idx]
    stratify_temp = temp_targets if np.bincount(temp_targets).min() >= 2 else None
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=stratify_temp
    )

    return VisionBundle(
        train_loader=DataLoader(Subset(train_ds, train_idx), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(Subset(eval_ds, val_idx), batch_size=batch_size, shuffle=False),
        test_loader=DataLoader(Subset(eval_ds, test_idx), batch_size=batch_size, shuffle=False),
        num_classes=len(train_ds.classes),
        class_names=list(train_ds.classes),
        in_channels=3,
        image_size=image_size,
        n_samples=len(targets),
        split_counts={"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        test_paths=[Path(eval_ds.samples[i][0]) for i in test_idx],
        test_labels=[int(eval_ds.samples[i][1]) for i in test_idx],
        eval_transform=eval_tf,
        augmentation=augmentation,
    )
