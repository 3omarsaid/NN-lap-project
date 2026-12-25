# === Member 4: Convolutional Neural Network (CNN) ===
from __future__ import annotations

import torch
from torch import nn


class CNN(nn.Module):
    """Compact 3-block CNN with BatchNorm and Global Average Pooling."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        base_channels: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)

    def layer_summary(self, image_size: int) -> list[dict[str, str | int]]:
        """Trace output shape and trainable parameters for each CNN block."""
        rows: list[dict[str, str | int]] = []
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        x = torch.zeros(1, self.in_channels, image_size, image_size, device=device)
        stages = [
            ("Block 1 (Conv+BN+ReLU+MaxPool)", self.block1),
            ("Block 2 (Conv+BN+ReLU+MaxPool)", self.block2),
            ("Block 3 (Conv+BN+ReLU+GAP)", self.block3),
            ("Classifier (Flatten+Dropout+Linear)", self.classifier),
        ]
        with torch.no_grad():
            for name, block in stages:
                x = block(x)
                params = sum(p.numel() for p in block.parameters() if p.requires_grad)
                rows.append({"Stage": name, "Output Shape": str(tuple(x.shape)), "Params": params})
        self.train(was_training)
        return rows
