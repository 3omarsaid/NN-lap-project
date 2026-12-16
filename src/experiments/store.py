from __future__ import annotations

import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models import CNN, MLP

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAVED_MODELS_DIR = PROJECT_ROOT / "artifacts" / "saved_models"


def slugify_id(name: str) -> str:
    """Convert a display label into a safe directory/file identifier."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower() or "model"


class ModelStore:
    """Simple disk store saving config/history/metrics JSON alongside PyTorch model.pt."""

    def __init__(self, root: str | Path = SAVED_MODELS_DIR) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def list_models(self) -> list[str]:
        required = {"config.json", "history.json", "metrics.json", "model.pt"}
        if not self.root.exists():
            return []
        return [
            p.name
            for p in sorted(self.root.iterdir())
            if p.is_dir() and required.issubset({f.name for f in p.iterdir()})
        ]

    def save(
        self,
        model_id: str,
        config: dict[str, Any],
        history: list[dict],
        metrics: dict[str, Any],
        model: nn.Module,
        overwrite: bool = True,
    ) -> Path:
        dest = self.root / model_id
        if dest.exists() and overwrite:
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=False)
        for name, obj in (("config", config), ("history", history), ("metrics", metrics)):
            (dest / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
        torch.save(model.state_dict(), dest / "model.pt")
        return dest

    def load_metadata(self, model_id: str) -> dict[str, Any]:
        src = self.root / model_id
        return {
            name: json.loads((src / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("config", "history", "metrics")
        }

    def load_weights(self, model_id: str, model: nn.Module) -> nn.Module:
        state = torch.load(self.root / model_id / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model

    def load_model(
        self, model_id: str
    ) -> tuple[nn.Module, dict[str, Any], list[dict], dict[str, Any]]:
        """Load config, history, metrics, and weights for a saved model."""
        meta = self.load_metadata(model_id)
        model = self.build_model(meta["config"])
        self.load_weights(model_id, model)
        model.eval()
        return model, meta["config"], meta["history"], meta["metrics"]

    def delete(self, model_id: str) -> None:
        shutil.rmtree(self.root / model_id, ignore_errors=True)

    @staticmethod
    def build_model(config: dict[str, Any]) -> nn.Module:
        """Reconstruct an MLP or CNN architecture from its saved config dict."""
        modality = config.get("modality", "tabular")
        model_type = str(config.get("model_type", "mlp")).lower()
        dropout = float(config.get("dropout", 0.0))
        if modality == "vision":
            in_ch = int(config.get("in_channels", 1))
            h, w = config.get("image_size", [28, 28])
            n_classes = int(config.get("num_classes", 2))
            if model_type == "mlp":
                hidden = list(config.get("hidden_layers", [128, 64]))
                return MLP(
                    in_ch * int(h) * int(w), hidden, n_classes, dropout=dropout, flatten_input=True
                )
            return CNN(
                num_classes=n_classes,
                in_channels=in_ch,
                dropout=dropout,
                base_channels=int(config.get("base_channels", 16)),
            )

        return MLP(
            int(config["input_dim"]),
            list(config["hidden_layers"]),
            int(config["output_dim"]),
            config.get("activation", "relu"),
            dropout,
        )

    @staticmethod
    def export_checkpoint_bytes(
        model: nn.Module, config: dict[str, Any], metrics: dict[str, Any]
    ) -> bytes:
        """Serialize model weights, config, and metrics into a single .pt byte buffer."""
        clean_config = json.loads(json.dumps(config))
        clean_metrics = json.loads(json.dumps(metrics))
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": clean_config,
            "metrics": clean_metrics,
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        return buf.getvalue()

    @classmethod
    def load_checkpoint_bytes(cls, raw: bytes) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
        """Load a .pt checkpoint buffer and reconstruct the model with its weights."""
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        config = dict(payload["config"])
        metrics = dict(payload.get("metrics", {}))
        model = cls.build_model(config)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, config, metrics
