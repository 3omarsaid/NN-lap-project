# === Member 3: Multi-Layer Perceptron (MLP) ===
from __future__ import annotations

import torch
from torch import nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
}


class MLP(nn.Module):
    """Configurable Multi-Layer Perceptron for tabular or flattened image inputs."""

    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[int],
        output_dim: int,
        activation: str = "relu",
        dropout: float = 0.0,
        flatten: bool = False,
    ) -> None:
        super().__init__()
        act_cls = _ACTIVATIONS.get(activation.lower())
        if act_cls is None:
            raise ValueError(
                f"Unsupported activation '{activation}'. Choose from {list(_ACTIVATIONS)}."
            )

        layers: list[nn.Module] = [nn.Flatten()] if flatten else []
        prev = input_dim
        for width in hidden_layers:
            layers.extend([nn.Linear(prev, width), act_cls()])
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = width
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def layer_summary(self, input_shape: tuple[int, ...]) -> list[dict[str, str | int]]:
        """Trace output shape and trainable parameters for each layer."""
        rows: list[dict[str, str | int]] = []
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        x = torch.zeros(1, *input_shape, device=device)
        with torch.no_grad():
            for idx, layer in enumerate(self.net):
                x = layer(x)
                params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
                rows.append(
                    {
                        "Layer": f"{idx + 1}. {layer.__class__.__name__}",
                        "Output Shape": str(tuple(x.shape)),
                        "Params": params,
                    }
                )
        self.train(was_training)
        return rows


def count_params(model: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
