from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VISION_DIR = PROJECT_ROOT / "data" / "vision"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class VisionFolderInfo:
    name: str
    folder: Path
    class_names: list[str]
    samples: list[tuple[Path, int]]
    in_channels: int
    image_size: tuple[int, int]
    class_counts: dict[str, int]


@dataclass(frozen=True)
class VisionLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: list[str]
    in_channels: int
    image_size: tuple[int, int]
    mean: list[float]
    std: list[float]
    split_counts: dict[str, int]
    class_counts: dict[str, int]
    total_samples: int
    augmentation_steps: list[str]
    test_paths: list[Path]


class ImageFolderDataset(Dataset):
    """PyTorch Dataset loading images from <root>/<class>/*.png|jpg."""

    def __init__(
        self, samples: list[tuple[Path, int]], in_channels: int = 3, transform: Any = None
    ) -> None:
        self.samples = samples
        self.in_channels = in_channels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        mode = "L" if self.in_channels == 1 else "RGB"
        with Image.open(path) as img:
            converted = img.convert(mode)
            tensor = (
                self.transform(converted) if self.transform is not None else v2.ToImage()(converted)
            )
        return tensor, label


def list_vision_datasets() -> list[Path]:
    """Return sorted image dataset folders in data/vision/ having >= 2 class subdirs."""
    if not VISION_DIR.exists():
        return []
    folders = []
    for sub in sorted(VISION_DIR.iterdir()):
        if sub.is_dir() and sum(1 for c in sub.iterdir() if c.is_dir()) >= 2:
            folders.append(sub)
    return folders


def inspect_vision_folder(folder_path: str | Path, name: str | None = None) -> VisionFolderInfo:
    """Scan <root>/<class_name>/* and inspect channels, resolution, and classes."""
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Vision dataset directory not found: {root}")

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()], key=lambda p: p.name.lower())
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least 2 class subdirectories inside {root}")

    class_names = [d.name for d in class_dirs]
    samples: list[tuple[Path, int]] = []
    class_counts: dict[str, int] = {}
    for class_idx, class_dir in enumerate(class_dirs):
        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        class_counts[class_dir.name] = len(files)
        samples.extend((file_path, class_idx) for file_path in files)

    if not samples:
        raise ValueError(f"No image files found inside class folders of {root}")

    with Image.open(samples[0][0]) as first_img:
        in_channels = 1 if first_img.mode in {"L", "1"} else 3
        width, height = first_img.size

    return VisionFolderInfo(
        name=name or root.name,
        folder=root,
        class_names=class_names,
        samples=samples,
        in_channels=in_channels,
        image_size=(height, width),
        class_counts=class_counts,
    )


def compute_train_channel_stats(
    train_samples: list[tuple[Path, int]], in_channels: int, image_size: tuple[int, int]
) -> tuple[list[float], list[float]]:
    """Compute channel-wise mean and std strictly on the training split (leakage-free)."""
    mode = "L" if in_channels == 1 else "RGB"
    ch_sum = np.zeros(in_channels, dtype=np.float64)
    ch_sq = np.zeros(in_channels, dtype=np.float64)
    pixels = 0
    for path, _ in train_samples:
        with Image.open(path) as img:
            arr = (
                np.asarray(
                    img.convert(mode).resize((image_size[1], image_size[0])), dtype=np.float64
                )
                / 255.0
            )
            if arr.ndim == 2:
                arr = arr[:, :, None]
            ch_sum += arr.sum(axis=(0, 1))
            ch_sq += (arr**2).sum(axis=(0, 1))
            pixels += arr.shape[0] * arr.shape[1]

    mean = ch_sum / max(pixels, 1)
    std = np.sqrt(np.maximum(ch_sq / max(pixels, 1) - mean**2, 1e-8))
    return [round(float(m), 4) for m in mean], [round(float(s), 4) for s in std]


def build_vision_transforms(
    mean: list[float], std: list[float], image_size: tuple[int, int], augment: bool = False
) -> tuple[v2.Compose, list[str]]:
    """Build deterministic eval or augmented train transforms."""
    steps: list[object] = [v2.ToImage(), v2.Resize(list(image_size), antialias=True)]
    names = [f"Resize({image_size[0]}x{image_size[1]})"]
    if augment:
        steps.extend(
            [
                v2.RandomRotation(15),
                v2.RandomAffine(0, translate=(0.08, 0.08)),
                v2.RandomHorizontalFlip(0.5),
            ]
        )
        names.extend(["RandomRotation(15)", "RandomAffine(8%)", "HorizontalFlip(0.5)"])
    steps.extend([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=mean, std=std)])
    names.append("Scale[0,1] + Normalize(train stats)")
    return v2.Compose(steps), names


def load_vision_folder(
    folder_path: str | Path,
    batch_size: int = 64,
    max_samples: int = 1_600,
    augment: bool = False,
    image_size: tuple[int, int] | None = None,
    seed: int = 42,
) -> VisionLoaders:
    """Load any image folder with 70/15/15 stratified split and train-only normalization."""
    info = inspect_vision_folder(folder_path)
    resolved_size = image_size or info.image_size
    indices = np.arange(len(info.samples))
    labels = np.array([lbl for _, lbl in info.samples])

    if max_samples and max_samples < len(indices):
        indices, _ = train_test_split(
            indices, train_size=max_samples, random_state=seed, stratify=labels
        )
    train_idx, hold_idx = train_test_split(
        indices, test_size=0.30, random_state=seed, stratify=labels[indices]
    )
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=0.50, random_state=seed, stratify=labels[hold_idx]
    )

    train_samples = [info.samples[int(i)] for i in train_idx]
    val_samples = [info.samples[int(i)] for i in val_idx]
    test_samples = [info.samples[int(i)] for i in test_idx]

    mean, std = compute_train_channel_stats(train_samples, info.in_channels, resolved_size)
    train_tf, aug_steps = build_vision_transforms(mean, std, resolved_size, augment=augment)
    eval_tf, _ = build_vision_transforms(mean, std, resolved_size, augment=False)

    gen = torch.Generator().manual_seed(seed)
    return VisionLoaders(
        train=DataLoader(
            ImageFolderDataset(train_samples, info.in_channels, train_tf),
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
        ),
        val=DataLoader(
            ImageFolderDataset(val_samples, info.in_channels, eval_tf),
            batch_size=max(batch_size, 128),
        ),
        test=DataLoader(
            ImageFolderDataset(test_samples, info.in_channels, eval_tf),
            batch_size=max(batch_size, 128),
        ),
        class_names=info.class_names,
        in_channels=info.in_channels,
        image_size=resolved_size,
        mean=mean,
        std=std,
        split_counts={
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
            "total": len(indices),
        },
        class_counts=info.class_counts,
        total_samples=len(indices),
        augmentation_steps=aug_steps,
        test_paths=[p for p, _ in test_samples],
    )


def load_vision_data(
    name_or_path: str | Path,
    batch_size: int = 64,
    max_samples: int = 1_600,
    augment: bool = False,
    image_size: tuple[int, int] | None = None,
    seed: int = 42,
) -> VisionLoaders:
    """Resolve a folder under data/vision/ or a custom path and build DataLoaders."""
    candidate = VISION_DIR / str(name_or_path)
    folder = candidate if candidate.is_dir() else Path(name_or_path)
    return load_vision_folder(
        folder,
        batch_size=batch_size,
        max_samples=max_samples,
        augment=augment,
        image_size=image_size,
        seed=seed,
    )
