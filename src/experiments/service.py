from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.datasets import (
    TabularData,
    VisionLoaders,
    load_tabular_csv,
    load_vision_data,
    split_tabular_data,
)
from src.datasets.vision import build_vision_transforms
from src.evaluation import classification_metrics, diagnose, regression_metrics
from src.models import CNN, MLP, count_parameters
from src.training import Trainer, get_default_device

# === Member 3: Tabular MLP Experiments & Overfitting Suite ===


@dataclass
class BenchmarkResult:
    name: str
    config: dict[str, Any]
    history: list[dict]
    metrics: dict[str, Any]
    model: nn.Module
    predictions: torch.Tensor
    targets: torch.Tensor
    samples: torch.Tensor | None = None
    class_names: list[str] | None = None
    layer_summary: list[dict[str, Any]] | None = None
    preprocessor: Any | None = None
    raw_test_df: pd.DataFrame | None = None
    feature_names: list[str] | None = None
    normalization_stats: dict[str, Any] | None = None


class BenchmarkService:
    def __init__(self, seed: int = 42, device: str | None = None) -> None:
        self.seed = seed
        self.device = device or get_default_device()
        torch.manual_seed(seed)
        np.random.seed(seed)

    def run_tabular(
        self,
        data: TabularData | str | Path,
        hidden_layers: list[int] | None = None,
        activation: str = "relu",
        dropout: float = 0.0,
        weight_decay: float = 0.0,
        early_stopping: bool = False,
        patience: int = 10,
        epochs: int = 80,
        batch_size: int = 32,
        learning_rate: float = 0.01,
    ) -> BenchmarkResult:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        resolved = load_tabular_csv(data) if isinstance(data, (str, Path)) else data
        split = split_tabular_data(resolved, seed=self.seed)
        hidden = hidden_layers or [64, 32]

        if resolved.task == "regression":
            task, out_dim, criterion = "regression", 1, nn.MSELoss()
        else:
            n_classes = int(np.unique(resolved.y).size)
            task, out_dim, criterion = (
                ("binary", 1, nn.BCEWithLogitsLoss())
                if n_classes == 2
                else ("multiclass", n_classes, nn.CrossEntropyLoss())
            )

        in_dim = split.x_train.shape[1]
        model = MLP(in_dim, hidden, out_dim, activation, dropout)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        trainer = Trainer(model, optimizer, criterion, task, self.device, early_stopping, patience)

        train_loader = self._tabular_loader(split.x_train, split.y_train, batch_size, True)
        val_loader = self._tabular_loader(split.x_val, split.y_val, batch_size, False)
        test_loader = self._tabular_loader(split.x_test, split.y_test, batch_size, False)
        training = trainer.fit(train_loader, val_loader, epochs)
        test_loss, preds, targets = trainer.evaluate(test_loader)

        if resolved.task == "regression":
            native_preds = split.preprocessor.inverse_transform_target(preds.numpy())
            native_targs = split.preprocessor.inverse_transform_target(targets.numpy())
            metrics = regression_metrics(native_preds, native_targs)
            res_preds = torch.as_tensor(native_preds, dtype=torch.float32)
            res_targs = torch.as_tensor(native_targs, dtype=torch.float32)
        else:
            metrics = classification_metrics(preds.numpy(), targets.numpy())
            res_preds, res_targs = preds, targets

        idx = (training.best_epoch - 1) if (early_stopping and training.best_epoch >= 1) else -1
        final = training.history[idx]
        tr_loss = float(final["train_loss"] or 0.0)
        va_loss = float(final["val_loss"] or 0.0)
        metrics.update(
            {
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "test_loss": float(test_loss),
                "train_accuracy": final["train_accuracy"],
                "val_accuracy": final["val_accuracy"],
                "generalization_gap": abs(va_loss - tr_loss),
                "parameters": count_parameters(model),
                "best_epoch": training.best_epoch,
                "stopped_epoch": training.stopped_epoch,
            }
        )
        metrics["diagnostics"] = diagnose(metrics, modality="tabular", model_type="mlp")
        config = {
            "modality": "tabular",
            "model_type": "mlp",
            "dataset": resolved.name,
            "task": resolved.task,
            "hidden_layers": hidden,
            "activation": activation,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "early_stopping": early_stopping,
            "patience": patience,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "input_dim": in_dim,
            "output_dim": out_dim,
            "class_names": resolved.class_names,
            "seed": self.seed,
        }
        return BenchmarkResult(
            name=resolved.name,
            config=config,
            history=training.history,
            metrics=metrics,
            model=model,
            predictions=res_preds,
            targets=res_targs,
            samples=torch.as_tensor(split.x_test, dtype=torch.float32),
            class_names=resolved.class_names,
            layer_summary=model.describe_layers((in_dim,)),
            preprocessor=split.preprocessor,
            raw_test_df=split.raw_test_df,
            feature_names=resolved.feature_names,
        )

    def run_overfitting_suite(
        self,
        data: TabularData | str | Path,
        epochs: int = 80,
        hidden_layers: list[int] | None = None,
    ) -> dict[str, BenchmarkResult]:
        """Run 4 controlled variants: Baseline, Dropout, L2 Weight Decay, and Early Stopping."""
        hidden = hidden_layers or [128, 64, 32]
        lr = 0.005
        arms = {
            "Baseline (No Reg)": self.run_tabular(
                data, hidden_layers=hidden, epochs=epochs, learning_rate=lr
            ),
            "Dropout (p=0.4)": self.run_tabular(
                data, hidden_layers=hidden, epochs=epochs, learning_rate=lr, dropout=0.4
            ),
            "L2 (wd=0.01)": self.run_tabular(
                data, hidden_layers=hidden, epochs=epochs, learning_rate=lr, weight_decay=0.01
            ),
            "Early Stop (p=10)": self.run_tabular(
                data,
                hidden_layers=hidden,
                epochs=epochs,
                learning_rate=lr,
                early_stopping=True,
                patience=10,
            ),
        }
        for arm_name, result in arms.items():
            result.config["arm"] = arm_name
        return arms

    # === Member 4: Vision MLP vs. CNN Experiments ===

    def run_vision_model(
        self,
        model_type: str,
        loaders: VisionLoaders,
        dataset_label: str = "vision",
        epochs: int = 5,
        learning_rate: float = 0.001,
        dropout: float = 0.15,
        weight_decay: float = 0.0,
        early_stopping: bool = False,
        patience: int = 5,
        mlp_hidden: list[int] | None = None,
        base_channels: int = 16,
    ) -> BenchmarkResult:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        model_key = model_type.lower()
        c, (h, w) = loaders.in_channels, loaders.image_size
        n_classes = len(loaders.class_names)
        hidden = mlp_hidden or [128, 64]

        model: nn.Module = (
            MLP(c * h * w, hidden, n_classes, dropout=dropout, flatten_input=True)
            if model_key == "mlp"
            else CNN(
                num_classes=n_classes,
                in_channels=c,
                dropout=dropout,
                base_channels=base_channels,
            )
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        trainer = Trainer(
            model,
            optimizer,
            nn.CrossEntropyLoss(),
            "multiclass",
            self.device,
            early_stopping,
            patience,
        )
        training = trainer.fit(loaders.train, loaders.val, epochs)
        test_loss, preds, targets = trainer.evaluate(loaders.test)
        metrics = classification_metrics(preds.numpy(), targets.numpy())

        vis_idx = (training.best_epoch - 1) if (early_stopping and training.best_epoch >= 1) else -1
        final = training.history[vis_idx]
        tr_loss = float(final["train_loss"] or 0.0)
        va_loss = float(final["val_loss"] or 0.0)
        metrics.update(
            {
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "test_loss": float(test_loss),
                "train_accuracy": final["train_accuracy"],
                "val_accuracy": final["val_accuracy"],
                "generalization_gap": abs(va_loss - tr_loss),
                "parameters": count_parameters(model),
                "best_epoch": training.best_epoch,
                "stopped_epoch": training.stopped_epoch,
            }
        )
        metrics["diagnostics"] = diagnose(metrics, modality="vision", model_type=model_key)

        sample_imgs, sample_targets = next(iter(loaders.test))
        model.eval()
        with torch.no_grad():
            sample_preds = model(sample_imgs.to(self.device)).argmax(1).cpu()

        norm_stats = {
            "mean": loaders.mean,
            "std": loaders.std,
            "image_size": [h, w],
            "in_channels": c,
        }
        config = {
            "modality": "vision",
            "dataset": dataset_label,
            "model_type": model_key,
            "task": "classification",
            "in_channels": c,
            "image_size": [h, w],
            "num_classes": n_classes,
            "hidden_layers": hidden if model_key == "mlp" else [],
            "base_channels": base_channels if model_key == "cnn" else None,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "early_stopping": early_stopping,
            "class_names": loaders.class_names,
            "seed": self.seed,
        }
        return BenchmarkResult(
            name=model_key.upper(),
            config=config,
            history=training.history,
            metrics=metrics,
            model=model,
            predictions=sample_preds,
            targets=sample_targets,
            samples=sample_imgs,
            class_names=loaders.class_names,
            layer_summary=model.describe_layers((c, h, w)),
            normalization_stats=norm_stats,
        )

    def compare_vision(
        self,
        folder_path: str | Path = "blood_cells",
        augment: bool = False,
        batch_size: int = 64,
        max_samples: int = 1_600,
        epochs: int = 5,
        learning_rate: float = 0.001,
        dropout: float = 0.15,
        weight_decay: float = 0.0,
        early_stopping: bool = False,
        patience: int = 5,
        base_channels: int = 16,
        mlp_hidden: list[int] | None = None,
    ) -> dict[str, BenchmarkResult]:
        loaders = load_vision_data(
            folder_path,
            batch_size=batch_size,
            max_samples=max_samples,
            augment=augment,
            seed=self.seed,
        )
        label = Path(folder_path).name
        return {
            "MLP": self.run_vision_model(
                "mlp",
                loaders,
                dataset_label=label,
                epochs=epochs,
                learning_rate=learning_rate,
                dropout=dropout,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                patience=patience,
                mlp_hidden=mlp_hidden,
            ),
            "CNN": self.run_vision_model(
                "cnn",
                loaders,
                dataset_label=label,
                epochs=epochs,
                learning_rate=learning_rate,
                dropout=dropout,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                patience=patience,
                base_channels=base_channels,
            ),
        }

    # === Member 3: Tabular Single-Row Inference ===

    @staticmethod
    def predict_single_tabular(result: BenchmarkResult, row: dict[str, Any]) -> dict[str, Any]:
        if result.preprocessor is None:
            raise RuntimeError("This experiment does not carry a fitted preprocessor.")
        tensor = torch.as_tensor(result.preprocessor.transform_single(row), dtype=torch.float32)
        device = next(result.model.parameters()).device
        result.model.eval()
        with torch.no_grad():
            logits = result.model(tensor.to(device)).cpu()

        if result.config.get("task") == "regression":
            val = float(result.preprocessor.inverse_transform_target(logits.numpy())[0, 0])
            return {"task": "regression", "prediction": val}

        class_names = result.class_names or [str(i) for i in range(max(logits.shape[-1], 2))]
        if logits.shape[-1] == 1:
            p1 = float(torch.sigmoid(logits[0, 0]).item())
            probs = [1.0 - p1, p1]
        else:
            probs = torch.softmax(logits[0], dim=0).tolist()
        pred_idx = int(np.argmax(probs))
        return {
            "task": "classification",
            "predicted_class": class_names[pred_idx],
            "probabilities": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
        }

    # === Member 4: Vision Single-Image Inference ===

    @staticmethod
    def predict_single_image(result: BenchmarkResult, image: Image.Image) -> dict[str, Any]:
        stats = result.normalization_stats
        if not stats:
            raise RuntimeError("This vision experiment does not carry normalization metadata.")
        in_ch, (h, w) = int(stats["in_channels"]), stats["image_size"]
        converted = image.convert("L" if in_ch == 1 else "RGB")
        transform, _ = build_vision_transforms(
            list(stats["mean"]), list(stats["std"]), (int(h), int(w)), augment=False
        )
        tensor = transform(converted).unsqueeze(0)

        device = next(result.model.parameters()).device
        result.model.eval()
        with torch.no_grad():
            logits = result.model(tensor.to(device)).cpu()
        probs = torch.softmax(logits[0], dim=0).tolist()
        class_names = result.class_names or [str(i) for i in range(len(probs))]
        pred_idx = int(np.argmax(probs))

        payload: dict[str, Any] = {
            "predicted_class": class_names[pred_idx],
            "probabilities": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
        }
        if hasattr(result.model, "extract_feature_maps"):
            payload["feature_maps"] = result.model.extract_feature_maps(tensor.to(device))
        return payload

    @staticmethod
    def _tabular_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        x_t = torch.as_tensor(x, dtype=torch.float32)
        y_t = torch.as_tensor(
            y, dtype=torch.float32 if np.asarray(y).dtype.kind == "f" else torch.long
        )
        return DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=shuffle)


# === Member 7: Best Model Ranking & Selection ===


def select_best_experiment(results: dict[str, Any]) -> tuple[str, Any, str]:
    """Rank same-dataset experiments by test score minus an overfitting penalty."""
    if not results:
        raise ValueError("Cannot select best experiment from an empty dict.")

    def _metrics_of(val: Any) -> dict[str, Any]:
        return val.metrics if hasattr(val, "metrics") else val["metrics"]

    def _rank_key(item: tuple[str, Any]) -> tuple[float, float]:
        m = _metrics_of(item[1])
        score = float(m.get("accuracy", m.get("r2", 0.0)))
        overfit_pen = 0.15 * max(
            0.0, float(m.get("val_loss", 0.0)) - float(m.get("train_loss", 0.0))
        )
        return (score - overfit_pen, -float(m.get("val_loss", 0.0)))

    best_key, best_res = max(results.items(), key=_rank_key)
    m = _metrics_of(best_res)
    score_name = "R²" if "r2" in m else "Test Accuracy"
    score_val = float(m.get("accuracy", m.get("r2", 0.0)))
    reason = (
        f"Highest generalization-adjusted score: {score_name}={score_val:.4f}, "
        f"Val Loss={m.get('val_loss', 0.0):.4f}, Gen Gap={m.get('generalization_gap', 0.0):.4f}, "
        f"Params={m.get('parameters', 0):,}."
    )
    return best_key, best_res, reason
