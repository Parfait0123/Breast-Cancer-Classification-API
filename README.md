---
title: Breast Cancer Detection API
emoji: 🔬
colorFrom: pink
colorTo: red
sdk: docker
pinned: false
app_port: 7860
---

# Breast Cancer Detection API

API FastAPI déployée sur HuggingFace Spaces via Docker.

## Endpoints

| Méthode | URL | Description |
|---|---|---|
| GET | `/api/v1/health` | Statut de l'API et des modèles |
| POST | `/api/v1/predict/binary` | Prédiction binaire — upload image |
| POST | `/api/v1/predict/binary/base64` | Prédiction binaire — image Base64 |
| POST | `/api/v1/predict/multiclass` | Prédiction 8 classes — upload image |
| POST | `/api/v1/predict/multiclass/base64` | Prédiction 8 classes — image Base64 |

Documentation interactive : `/docs`
