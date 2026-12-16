from __future__ import annotations

import torch
from torch import nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leakyrelu": nn.LeakyReLU,
    "leaky_relu": nn.LeakyReLU,
}


class MLP(nn.Module):
    """From-scratch Multi-Layer Perceptron supporting Tabular and flattened Vision inputs.

    Tensor shape flow:
      - Tabular: (B, input_dim) -> [Linear -> (BN) -> Act -> (Dropout)]*L -> (B, output_dim)
      - Vision:  (B, C, H, W)   -> Flatten -> (B, C*H*W) -> ... -> (B, output_dim)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[int] | tuple[int, ...],
        output_dim: int,
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
        flatten_input: bool = False,
    ) -> None:
        super().__init__()
        if not hidden_layers:
            raise ValueError("hidden_layers must contain at least one layer")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        activation_cls = _ACTIVATIONS.get(activation.lower())
        if activation_cls is None:
            raise ValueError(f"Unsupported activation: {activation}")

        self.input_dim = input_dim
        self.hidden_layers = list(hidden_layers)
        self.output_dim = output_dim
        self.flatten_input = flatten_input

        modules: list[nn.Module] = []
        if flatten_input:
            modules.append(nn.Flatten())  # (B, C, H, W) -> (B, C * H * W)
        previous = input_dim
        for width in hidden_layers:
            modules.append(nn.Linear(previous, width))  # (B, previous) -> (B, width)
            if batch_norm:
                modules.append(nn.BatchNorm1d(width))
            modules.append(activation_cls())
            if dropout > 0.0:
                modules.append(nn.Dropout(dropout))  # Applied during training only (model.train())
            previous = width
        modules.append(nn.Linear(previous, output_dim))  # (B, previous) -> (B, output_dim)
        self.network = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def describe_layers(self, input_shape: tuple[int, ...]) -> list[dict[str, str | int]]:
        """Trace layer output shapes and parameter counts for Glass-Box UI inspection."""
        rows: list[dict[str, str | int]] = []
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        x = torch.zeros(1, *input_shape, device=device)
        with torch.no_grad():
            for idx, layer in enumerate(self.network):
                x = layer(x)
                params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
                rows.append(
                    {
                        "Stage": f"{idx + 1}. {layer.__class__.__name__}",
                        "Config": str(layer),
                        "Output Shape": str(tuple(x.shape)),
                        "Trainable Params": params,
                    }
                )
        self.train(was_training)
        return rows
