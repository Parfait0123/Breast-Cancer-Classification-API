"""
BreaKHisModel — Architecture exacte issue du notebook d'entraînement.
  - Backbone : tf_efficientnetv2_s.in21k_ft_in1k (timm)
  - Classifier custom : Linear(in_features→512) → ReLU → BN →
                        Linear(512→64) → ReLU → Dropout(0.5) → BN →
                        Linear(64→num_classes)
"""

import torch
import torch.nn as nn
import timm


class BreaKHisModel(nn.Module):
    def __init__(self, model_name: str, pretrained: bool = False, num_classes: int = 2):
        super().__init__()

        # Backbone — num_classes=0 supprime la tête de timm
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        in_features = self.backbone.num_features

        # Tête de classification identique au notebook
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.BatchNorm1d(64),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)
