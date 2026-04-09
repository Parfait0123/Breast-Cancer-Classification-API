"""
Routes FastAPI — 4 endpoints de prédiction + health check.
"""

import logging
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status

from app.config import get_settings
from app.security import require_api_key
from app.model_loader import get_binary_model, get_multiclass_model
from app.preprocessing import preprocess_bytes, preprocess_base64
from app.inference import run_inference
from app.schemas import (
    BinaryPredictionResponse,
    MulticlassPredictionResponse,
    Base64ImageRequest,
    HealthResponse,
)
from app.model_loader import _MODELS

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter()

# ─────────────────────────────────────────────────────────────────────────────
# HEALTH CHECK — public, pas d'auth
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Santé de l'API",
    tags=["System"],
)
async def health_check():
    return {
        "status": "ok",
        "models_loaded": {
            "binary": _MODELS["binary"] is not None,
            "multiclass": _MODELS["multiclass"] is not None,
        },
        "version": "1.0.0",
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/tiff", "image/bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


async def _read_and_validate_upload(file: UploadFile) -> bytes:
    """Lit et valide le fichier uploadé."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Type de fichier non supporté : {file.content_type}. "
                   f"Formats acceptés : JPEG, PNG, TIFF, BMP.",
        )
    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image trop volumineuse. Limite : 10 MB.",
        )
    return image_bytes


# ─────────────────────────────────────────────────────────────────────────────
# BINARY — UPLOAD
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/predict/binary",
    response_model=BinaryPredictionResponse,
    summary="Prédiction binaire (Benign / Malignant) — upload fichier",
    tags=["Prediction"],
)
async def predict_binary_upload(
    file: UploadFile = File(..., description="Image histologique (JPEG/PNG/TIFF/BMP)"),
    _: str = Depends(require_api_key),
):
    image_bytes = await _read_and_validate_upload(file)
    try:
        tensor = preprocess_bytes(image_bytes)
    except Exception as e:
        logger.error(f"Erreur preprocessing : {e}")
        raise HTTPException(status_code=422, detail=f"Impossible de décoder l'image : {e}")

    result = run_inference(get_binary_model(), tensor, settings.binary_classes)
    return {"model": "binary", **result}


# ─────────────────────────────────────────────────────────────────────────────
# BINARY — BASE64
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/predict/binary/base64",
    response_model=BinaryPredictionResponse,
    summary="Prédiction binaire (Benign / Malignant) — image Base64",
    tags=["Prediction"],
)
async def predict_binary_base64(
    body: Base64ImageRequest,
    _: str = Depends(require_api_key),
):
    try:
        tensor = preprocess_base64(body.image)
    except Exception as e:
        logger.error(f"Erreur preprocessing base64 : {e}")
        raise HTTPException(status_code=422, detail=f"Impossible de décoder le Base64 : {e}")

    result = run_inference(get_binary_model(), tensor, settings.binary_classes)
    return {"model": "binary", **result}


# ─────────────────────────────────────────────────────────────────────────────
# MULTICLASS — UPLOAD
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/predict/multiclass",
    response_model=MulticlassPredictionResponse,
    summary="Prédiction 8 classes histologiques — upload fichier",
    tags=["Prediction"],
)
async def predict_multiclass_upload(
    file: UploadFile = File(..., description="Image histologique (JPEG/PNG/TIFF/BMP)"),
    _: str = Depends(require_api_key),
):
    image_bytes = await _read_and_validate_upload(file)
    try:
        tensor = preprocess_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Impossible de décoder l'image : {e}")

    result = run_inference(get_multiclass_model(), tensor, settings.multiclass_classes)
    return {"model": "multiclass", **result}


# ─────────────────────────────────────────────────────────────────────────────
# MULTICLASS — BASE64
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/predict/multiclass/base64",
    response_model=MulticlassPredictionResponse,
    summary="Prédiction 8 classes histologiques — image Base64",
    tags=["Prediction"],
)
async def predict_multiclass_base64(
    body: Base64ImageRequest,
    _: str = Depends(require_api_key),
):
    try:
        tensor = preprocess_base64(body.image)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Impossible de décoder le Base64 : {e}")

    result = run_inference(get_multiclass_model(), tensor, settings.multiclass_classes)
    return {"model": "multiclass", **result}
