from pydantic import BaseModel, Field
from typing import Optional


# ── Requêtes ─────────────────────────────────────────────────────────────────

class Base64ImageRequest(BaseModel):
    image: str = Field(
        ...,
        description="Image encodée en Base64 (raw ou avec préfixe data:image/...;base64,)",
        examples=["data:image/jpeg;base64,/9j/4AAQSkZJRg..."],
    )


# ── Réponses communes ─────────────────────────────────────────────────────────

class PredictionClass(BaseModel):
    label: str = Field(..., description="Nom de la classe prédite")
    confidence: float = Field(..., description="Score de confiance (0.0 – 1.0)", ge=0.0, le=1.0)


class BinaryPredictionResponse(BaseModel):
    model: str = Field("binary", description="Modèle utilisé")
    prediction: str = Field(..., description="Classe prédite : Benign ou Malignant")
    confidence: float = Field(..., description="Confiance sur la classe prédite (0.0 – 1.0)")
    probabilities: dict[str, float] = Field(
        ..., description="Probabilités pour chaque classe"
    )


class MulticlassPredictionResponse(BaseModel):
    model: str = Field("multiclass", description="Modèle utilisé")
    prediction: str = Field(..., description="Classe histologique prédite parmi les 8")
    confidence: float = Field(..., description="Confiance sur la classe prédite (0.0 – 1.0)")
    probabilities: dict[str, float] = Field(
        ..., description="Probabilités pour chacune des 8 classes"
    )
    top3: list[PredictionClass] = Field(..., description="Top 3 des classes les plus probables")


class HealthResponse(BaseModel):
    status: str
    models_loaded: dict[str, bool]
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None
