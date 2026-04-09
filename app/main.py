"""
Breast Cancer Detection API
──────────────────────────
Déployée sur HuggingFace Spaces (Docker).
Deux modèles EfficientNetV2S :
  • Binaire  — Benign vs Malignant
  • 8 classes — Adenosis, Fibroadenoma, FEA, LN, MC, PC, PT, TA
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.config import get_settings
from app.model_loader import load_all_models
from app.routes import router

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()

# ── Rate Limiter ──────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])


# ── Lifespan — chargement des modèles au démarrage ───────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage de l'API — chargement des modèles...")
    load_all_models()
    logger.info("✅ Modèles prêts. API opérationnelle.")
    yield
    logger.info("🛑 Arrêt de l'API.")


# ── Application ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Breast Cancer Detection API",
    description="""
## API de Détection du Cancer du Sein

Utilise deux modèles **EfficientNetV2S** fine-tunés sur le dataset **BreaKHis** :

| Endpoint | Modèle | Sortie |
|---|---|---|
| `/predict/binary` | Binaire | Benign / Malignant |
| `/predict/multiclass` | 8 classes | Adenosis, Fibroadenoma, FEA, LN, MC, PC, PT, TA |

### Authentification
Toutes les requêtes de prédiction nécessitent le header **`X-API-Key`**.

### Format d'image
- Upload fichier (`multipart/form-data`) : JPEG, PNG, TIFF, BMP — max 10 MB
- Base64 JSON : raw Base64 ou avec préfixe `data:image/...;base64,`

### Preprocessing
- Resize 200×200
- Normalisation : mean=[0.8037, 0.6529, 0.7739], std=[0.0919, 0.1195, 0.0910]
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware CORS ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restreindre en production aux domaines du site web
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Rate limiting ─────────────────────────────────────────────────────────────
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(router, prefix="/api/v1")


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Erreur non gérée : {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Erreur interne du serveur.", "code": "INTERNAL_ERROR"},
    )


# ── Root redirect ─────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Breast Cancer Detection API v1.0.0 — voir /docs pour la documentation."}
