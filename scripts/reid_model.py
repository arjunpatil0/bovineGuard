"""
Re-ID embedding extractor for BovineGuard.

This module supports two inference modes:
1) Torch checkpoint (.pth) with EfficientNet-B0 + 256-d embedding head.
2) Fallback feature mode from ImageNet EfficientNet-B0 when no .pth is provided.

Output embeddings are always L2-normalized for cosine similarity matching.
"""

import os
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models


class EfficientNetReID(nn.Module):
    """EfficientNet-B0 backbone + 256-d projection head."""

    def __init__(self, embedding_dim: int = 256, pretrained_backbone: bool = False) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = models.efficientnet_b0(weights=weights)

        # Remove classifier, keep convolutional trunk.
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        in_features = backbone.classifier[1].in_features

        self.embedding_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.embedding_head(x)
        x = nn.functional.normalize(x, p=2, dim=1)
        return x


class ReIDEmbedder:
    """High-level embedding extractor for BGR crops."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        input_size: int = 224,
        embedding_dim: int = 256,
    ) -> None:
        self.input_size = input_size
        self.device = torch.device(device if device else ("mps" if torch.backends.mps.is_available() else "cpu"))

        if checkpoint_path and os.path.isfile(checkpoint_path):
            self.model = EfficientNetReID(embedding_dim=embedding_dim, pretrained_backbone=False)
            state = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            cleaned = {k.replace("module.", ""): v for k, v in state.items()}
            self.model.load_state_dict(cleaned, strict=False)
            self.mode = "trained_checkpoint"
        else:
            # Fallback mode to keep pipeline executable before Kaggle training.
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            net = models.efficientnet_b0(weights=weights)
            net.classifier = nn.Identity()
            self.model = net
            self.mode = "imagenet_fallback"

        self.model.to(self.device)
        self.model.eval()

    def _preprocess(self, crop_bgr: np.ndarray) -> torch.Tensor:
        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError("Empty crop passed to ReIDEmbedder")

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        x = rgb.astype(np.float32) / 255.0

        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, axis=0)

        return torch.from_numpy(x).to(self.device)

    @torch.no_grad()
    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        x = self._preprocess(crop_bgr)
        feat = self.model(x)

        if isinstance(feat, (tuple, list)):
            feat = feat[0]

        feat = feat.reshape(feat.shape[0], -1)
        feat = nn.functional.normalize(feat, p=2, dim=1)
        vec = feat[0].detach().cpu().numpy().astype(np.float32)
        return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)
