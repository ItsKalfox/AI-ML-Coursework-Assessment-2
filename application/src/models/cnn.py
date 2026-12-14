"""Convolutional Neural Network (CNN) architectures for FER2013.

This module defines the reusable `ExpressionCNN` architecture shared across:
  - Notebook 02 (Baseline CNN: no batch norm, no dropout)
  - Notebook 03 (Controlled ablation experiments: configurable batch norm & dropout)
  - Notebook 04 (Final model comparison & evaluation)
  - Real-time Python/OpenCV desktop application (`application/src/realtime/inference.py`)

Keeping a single canonical model class ensures that any saved `.pth` checkpoint
can be loaded independently of notebook execution with zero architecture drift.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class ExpressionCNN(nn.Module):
    """3-block VGG-style CNN for 48x48 single-channel grayscale facial expressions.

    Spatial resolution progression (for 48x48 input):
      Input   : (B,   1, 48, 48)
      Block 1 : (B,  32, 24, 24)  [Conv3x3(1->32) -> Conv3x3(32->32) -> MaxPool2x2]
      Block 2 : (B,  64, 12, 12)  [Conv3x3(32->64) -> Conv3x3(64->64) -> MaxPool2x2]
      Block 3 : (B, 128,  6,  6)  [Conv3x3(64->128) -> Conv3x3(128->128) -> MaxPool2x2]
      Flatten : (B, 4608)         [128 * 6 * 6]
      FC1     : (B, 256)          [Linear(4608->256) -> ReLU]
      Output  : (B, 7)            [Linear(256->num_classes) -> raw logits]

    Parameters
    ----------
    num_classes : int
        Number of output expression classes (7 for FER2013).
    use_batch_norm : bool
        If True, inserts BatchNorm2d after every Conv2d layer and BatchNorm1d
        after the hidden Linear layer.
    dropout_conv : float
        Dropout probability applied after each convolutional pooling block
        (0.0 disables convolutional dropout).
    dropout_fc : float
        Dropout probability applied after the hidden fully connected layer
        (0.0 disables FC dropout).
    """

    def __init__(
        self,
        num_classes: int = 7,
        use_batch_norm: bool = False,
        dropout_conv: float = 0.0,
        dropout_fc: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.use_batch_norm = bool(use_batch_norm)
        self.dropout_conv = float(dropout_conv)
        self.dropout_fc = float(dropout_fc)

        self.block1 = self._make_conv_block(1, 32)
        self.block2 = self._make_conv_block(32, 64)
        self.block3 = self._make_conv_block(64, 128)

        fc_layers: list[nn.Module] = [
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256, bias=not self.use_batch_norm),
        ]
        if self.use_batch_norm:
            fc_layers.append(nn.BatchNorm1d(256))
        fc_layers.append(nn.ReLU(inplace=True))
        if self.dropout_fc > 0.0:
            fc_layers.append(nn.Dropout(p=self.dropout_fc))
        fc_layers.append(nn.Linear(256, self.num_classes))

        self.classifier = nn.Sequential(*fc_layers)
        self._init_weights()

    def _make_conv_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Build a 2-layer 3x3 convolutional block followed by 2x2 max pooling."""
        layers: list[nn.Module] = []
        use_bias = not self.use_batch_norm

        # First 3x3 convolution (padding=1 preserves spatial height and width)
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=use_bias))
        if self.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        # Second 3x3 convolution (increases receptive field to 5x5 within the block)
        layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=use_bias))
        if self.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        # 2x2 Max Pooling halves height and width while adding local shift invariance
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        if self.dropout_conv > 0.0:
            layers.append(nn.Dropout2d(p=self.dropout_conv))

        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Apply Kaiming (He) initialisation for ReLU layers for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw unnormalised class logits of shape (batch_size, num_classes)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)

    def get_config(self) -> Dict[str, Any]:
        """Return a JSON-serialisable dict describing this model configuration."""
        return {
            "architecture": "ExpressionCNN",
            "num_classes": self.num_classes,
            "use_batch_norm": self.use_batch_norm,
            "dropout_conv": self.dropout_conv,
            "dropout_fc": self.dropout_fc,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ExpressionCNN":
        """Reconstruct an ExpressionCNN instance from a saved checkpoint config dict."""
        return cls(
            num_classes=int(config.get("num_classes", 7)),
            use_batch_norm=bool(config.get("use_batch_norm", False)),
            dropout_conv=float(config.get("dropout_conv", 0.0)),
            dropout_fc=float(config.get("dropout_fc", 0.0)),
        )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total and trainable parameters in a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
