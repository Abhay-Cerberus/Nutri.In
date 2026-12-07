"""Stage 4 Portion Regressor: image backbone features + dish one-hot -> MLP head (Huber loss)."""

import os
from typing import Any, Dict, List, Optional, Sequence


def create_portion_regressor(num_dishes: int = 30, backbone_name: str = "convnext_small.fb_in22k_ft_in1k", pretrained: bool = True, hidden_dim: int = 256):
    """Build a PyTorch module combining frozen ConvNeXt image features with dish one-hot embedding."""
    import timm
    import torch
    import torch.nn as nn

    backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
    for param in backbone.parameters():
        param.requires_grad = False

    feature_dim = backbone.num_features

    class PortionRegressorNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.num_dishes = num_dishes
            self.head = nn.Sequential(
                nn.Linear(feature_dim + num_dishes, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, images, dish_indices):
            with torch.no_grad():
                feats = self.backbone(images)
            one_hot = torch.nn.functional.one_hot(dish_indices, num_classes=self.num_dishes).float()
            combined = torch.cat([feats, one_hot], dim=1)
            return self.head(combined).squeeze(1)

    return PortionRegressorNet()


def compute_huber_loss_numpy(y_true: Sequence[float], y_pred: Sequence[float], delta: float = 25.0) -> float:
    """Reference Huber loss calculation (useful for tests and non-PyTorch validation)."""
    import numpy as np

    diff = np.abs(np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64))
    quadratic = np.minimum(diff, delta)
    linear = diff - quadratic
    return float(np.mean(0.5 * quadratic ** 2 + delta * linear))

