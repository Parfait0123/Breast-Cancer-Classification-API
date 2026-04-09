"""
Preprocessing — Réplique exacte du val_transform du notebook d'entraînement.
  Resize(200×200) → Normalize(mu, sigma) → ToTensorV2
Aucun data-augmentation en inférence.
"""

import io
import base64
from typing import Union

import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

from app.config import get_settings

settings = get_settings()

# ── Transform identique à val_transform du notebook ──────────────────────────
_TRANSFORM = A.Compose(
    [
        A.Resize(height=settings.input_size, width=settings.input_size),
        A.Normalize(mean=settings.normalize_mean, std=settings.normalize_std),
        ToTensorV2(),
    ]
)


def _pil_to_tensor(pil_image: Image.Image) -> torch.Tensor:
    """Convertit une PIL Image RGB en tensor normalisé prêt pour le modèle."""
    rgb = pil_image.convert("RGB")
    np_img = np.array(rgb)                          # (H, W, 3) uint8
    transformed = _TRANSFORM(image=np_img)["image"]  # (3, 200, 200) float32
    return transformed.unsqueeze(0)                  # (1, 3, 200, 200)


def preprocess_bytes(image_bytes: bytes) -> torch.Tensor:
    """Préprocesse des bytes image (multipart upload)."""
    pil = Image.open(io.BytesIO(image_bytes))
    return _pil_to_tensor(pil)


def preprocess_base64(b64_string: str) -> torch.Tensor:
    """Préprocesse une image encodée en Base64."""
    # Supporte le préfixe data:image/...;base64, ou raw base64
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    raw = base64.b64decode(b64_string)
    return preprocess_bytes(raw)
