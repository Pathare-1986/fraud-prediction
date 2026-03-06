"""
CNN model architecture for fraud detection.

Uses pretrained ResNet18 with custom head.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class ResNet18FraudDetector(nn.Module):
    """ResNet18-based fraud detection model."""

    def __init__(self, num_classes: int = 1, pretrained: bool = True):
        """
        Initialize model.

        Parameters
        ----------
        num_classes : int
            1 for binary classification (fraud/non-fraud)
        pretrained : bool
            Use ImageNet pretrained weights
        """
        super().__init__()

        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)

        # Replace final FC layer for binary classification
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input images (B, 3, 224, 224)

        Returns
        -------
        torch.Tensor
            Logits (B, 1)
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze all layers except FC head."""
        for name, param in self.backbone.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False

    def unfreeze_last_block(self):
        """Unfreeze last residual block and FC."""
        for name, param in self.backbone.named_parameters():
            if 'layer4' in name or 'layer3' in name or 'fc' in name:
                param.requires_grad = True

    def count_parameters(self) -> dict:
        """Count trainable and total parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}
