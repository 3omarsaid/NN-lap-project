from __future__ import annotations

import torch
from torch import nn


class CNN(nn.Module):
    """From-scratch 3-block Convolutional Neural Network for any channel count & image size.

    Architecture & tensor shape flow (for input shape (B, C, H, W)):
      - block1: Conv2d(C, 16, k=3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2)
                Output: (B, 16, H // 2, W // 2)
      - block2: Conv2d(16, 32, k=3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2)
                Output: (B, 32, H // 4, W // 4)
      - block3: Conv2d(32, 64, k=3, pad=1) -> BatchNorm2d -> ReLU -> AdaptiveAvgPool2d((1, 1))
                Output: (B, 64, 1, 1)  [Global Average Pooling removes fixed-size flattening!]
      - classifier: Flatten -> Dropout(p) -> Linear(64, num_classes)
                Output: (B, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 1,
        dropout: float = 0.15,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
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
        x = self.block1(x)  # (B, 16, H/2, W/2)
        x = self.block2(x)  # (B, 32, H/4, W/4)
        x = self.block3(x)  # (B, 64, 1, 1)
        return self.classifier(x)  # (B, num_classes)

    def extract_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return intermediate spatial activation maps from Block 1 and Block 2."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            f1 = self.block1(x)
            f2 = self.block2(f1)
        self.train(was_training)
        return {
            f"Block 1 ({self.base_channels} channels, low-level edges/textures)": f1.cpu(),
            f"Block 2 ({self.base_channels * 2} channels, higher-level spatial parts)": f2.cpu(),
        }

    def describe_layers(self, input_shape: tuple[int, ...]) -> list[dict[str, str | int]]:
        """Trace layer output shapes and parameter counts for Glass-Box UI inspection."""
        rows: list[dict[str, str | int]] = []
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        x = torch.zeros(1, *input_shape, device=device)
        stages = [
            ("1. Block 1 (Conv 3x3 + BN + ReLU + MaxPool)", self.block1),
            ("2. Block 2 (Conv 3x3 + BN + ReLU + MaxPool)", self.block2),
            ("3. Block 3 (Conv 3x3 + BN + ReLU + GlobalAvgPool)", self.block3),
            ("4. Classifier (Flatten + Dropout + Linear)", self.classifier),
        ]
        with torch.no_grad():
            for label, module in stages:
                x = module(x)
                params = sum(p.numel() for p in module.parameters() if p.requires_grad)
                rows.append(
                    {
                        "Stage": label,
                        "Config": " -> ".join(layer.__class__.__name__ for layer in module),
                        "Output Shape": str(tuple(x.shape)),
                        "Trainable Params": params,
                    }
                )
        self.train(was_training)
        return rows
