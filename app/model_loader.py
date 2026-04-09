"""
ModelManager — Téléchargement depuis HuggingFace Hub + cache en mémoire.
Les deux modèles sont chargés une seule fois au démarrage de l'API.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import hf_hub_download

from app.config import get_settings
from app.model_arch import BreaKHisModel

logger = logging.getLogger(__name__)

settings = get_settings()

_MODELS: dict[str, Optional[BreaKHisModel]] = {
    "binary": None,
    "multiclass": None,
}

DEVICE = torch.device("cpu")  # HF Spaces CPU tier


def _download_and_load(filename: str, num_classes: int) -> BreaKHisModel:
    """Télécharge le fichier .pth depuis HuggingFace et charge les poids."""
    logger.info(f"⬇️  Téléchargement de {filename} depuis {settings.hf_repo_id} ...")

    local_path = hf_hub_download(
        repo_id=settings.hf_repo_id,
        filename=filename,
        repo_type="model",
        # version tag : binaire = v1, multiclasse = v2
        revision="v1" if "model_2" in filename else "v2",
    )

    logger.info(f"✅  Fichier disponible à : {local_path}")

    model = BreaKHisModel(
        model_name=settings.model_name,
        pretrained=False,
        num_classes=num_classes,
    )

    state_dict = torch.load(local_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    logger.info(f"✅  Modèle ({num_classes} classes) chargé et en mode eval.")
    return model


def load_all_models() -> None:
    """Appelé une seule fois au startup de FastAPI."""
    _MODELS["binary"] = _download_and_load(
        settings.binary_model_filename,
        num_classes=len(settings.binary_classes),
    )
    _MODELS["multiclass"] = _download_and_load(
        settings.multiclass_model_filename,
        num_classes=len(settings.multiclass_classes),
    )


def get_binary_model() -> BreaKHisModel:
    if _MODELS["binary"] is None:
        raise RuntimeError("Le modèle binaire n'est pas chargé.")
    return _MODELS["binary"]


def get_multiclass_model() -> BreaKHisModel:
    if _MODELS["multiclass"] is None:
        raise RuntimeError("Le modèle multiclasse n'est pas chargé.")
    return _MODELS["multiclass"]
