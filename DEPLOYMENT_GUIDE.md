# 📖 Guide de Déploiement & Documentation API
## Breast Cancer Detection API — EfficientNetV2S

---

## 1. Structure du projet

```
breast-cancer-api/
├── Dockerfile
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
└── app/
    ├── __init__.py
    ├── main.py          # Entrée FastAPI
    ├── config.py        # Paramètres (pydantic-settings)
    ├── security.py      # Vérification API Key
    ├── model_arch.py    # Architecture BreaKHisModel
    ├── model_loader.py  # Téléchargement HF + cache mémoire
    ├── preprocessing.py # val_transform (Albumentations)
    ├── inference.py     # Moteur d'inférence
    ├── routes.py        # Endpoints FastAPI
    └── schemas.py       # Modèles Pydantic I/O
```

---

## 2. Déploiement sur HuggingFace Spaces

### Étape 1 — Préparer les modèles sur Kaggle → HuggingFace

Les modèles sont déjà sur ton repo Kaggle :
- **Modèle binaire** : `best_model_2.pth` (version v1 du repo)
- **Modèle multiclasse** : `best_model_1.pth` (version v2 du repo)

> ⚠️ Assure-toi que les deux fichiers sont bien dans les versions v1 et v2
> de `parfaitbotchi1/breast-cancer-efficientnetv2s` sur HuggingFace Models.

### Étape 2 — Créer le Space HuggingFace

```bash
# 1. Installer huggingface_hub CLI
pip install huggingface-hub

# 2. Se connecter
huggingface-cli login

# 3. Créer le Space (Docker, public)
huggingface-cli repo create breast-cancer-api --type space --space-sdk docker
```

Ou directement sur https://huggingface.co/new-space :
- SDK : **Docker**
- Visibility : Public (ou Private si tu veux restreindre)

### Étape 3 — Pousser le code

```bash
git clone https://huggingface.co/spaces/TON_USERNAME/breast-cancer-api
cd breast-cancer-api

# Copier tous les fichiers du projet ici
cp -r /chemin/vers/breast-cancer-api/* .

# Configurer l'API Key comme secret HF (jamais en clair dans le code !)
# → HuggingFace Space → Settings → Repository secrets
# Ajouter : API_KEY = ta-clé-secrète

git add .
git commit -m "feat: initial deployment"
git push
```

### Étape 4 — Configurer le secret API_KEY

Sur HuggingFace :
`Ton Space → Settings → Variables and secrets → New secret`

| Name | Value |
|---|---|
| `API_KEY` | `ton-api-key-generee-avec-openssl-rand-hex-32` |

---

## 3. Documentation API pour les développeurs web

### URL de base
```
https://TON_USERNAME-breast-cancer-api.hf.space/api/v1
```

### Authentification
Toutes les requêtes de prédiction nécessitent le header :
```
X-API-Key: <votre-clé-api>
```

---

### GET `/api/v1/health`
Vérifie que l'API et les modèles sont opérationnels. **Pas d'auth requise.**

**Réponse 200 :**
```json
{
  "status": "ok",
  "models_loaded": {
    "binary": true,
    "multiclass": true
  },
  "version": "1.0.0"
}
```

---

### POST `/api/v1/predict/binary`
Prédit si une tumeur est **bénigne ou maligne**.

**Headers :**
```
X-API-Key: <votre-clé>
Content-Type: multipart/form-data
```

**Body :** `form-data`
| Champ | Type | Description |
|---|---|---|
| `file` | File | Image histologique (JPEG/PNG/TIFF/BMP, max 10MB) |

**Réponse 200 :**
```json
{
  "model": "binary",
  "prediction": "Malignant",
  "confidence": 0.987432,
  "probabilities": {
    "Benign": 0.012568,
    "Malignant": 0.987432
  }
}
```

**Exemple JavaScript (fetch) :**
```javascript
const formData = new FormData();
formData.append('file', imageFile); // imageFile = objet File du <input>

const response = await fetch(
  'https://TON_USERNAME-breast-cancer-api.hf.space/api/v1/predict/binary',
  {
    method: 'POST',
    headers: { 'X-API-Key': 'votre-clé-api' },
    body: formData,
  }
);
const result = await response.json();
console.log(result.prediction);    // "Malignant"
console.log(result.confidence);    // 0.987432
```

---

### POST `/api/v1/predict/binary/base64`
Même prédiction binaire, mais l'image est envoyée en **JSON Base64**.

**Headers :**
```
X-API-Key: <votre-clé>
Content-Type: application/json
```

**Body JSON :**
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
}
```

**Réponse 200 :** (identique à l'endpoint upload)

**Exemple JavaScript :**
```javascript
// Convertir un File en base64
function fileToBase64(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = (e) => resolve(e.target.result); // inclut le préfixe data:...
    reader.readAsDataURL(file);
  });
}

const base64 = await fileToBase64(imageFile);

const response = await fetch(
  'https://TON_USERNAME-breast-cancer-api.hf.space/api/v1/predict/binary/base64',
  {
    method: 'POST',
    headers: {
      'X-API-Key': 'votre-clé-api',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ image: base64 }),
  }
);
const result = await response.json();
```

---

### POST `/api/v1/predict/multiclass`
Classifie parmi **8 types histologiques**.

**Body :** `form-data` (même format que binary)

**Réponse 200 :**
```json
{
  "model": "multiclass",
  "prediction": "Fibroadenoma",
  "confidence": 0.823451,
  "probabilities": {
    "Adenosis": 0.012341,
    "Fibroadenoma": 0.823451,
    "FEA": 0.031200,
    "LN": 0.008900,
    "MC": 0.054312,
    "PC": 0.023100,
    "PT": 0.034500,
    "TA": 0.012196
  },
  "top3": [
    { "label": "Fibroadenoma", "confidence": 0.823451 },
    { "label": "MC", "confidence": 0.054312 },
    { "label": "PT", "confidence": 0.034500 }
  ]
}
```

---

### POST `/api/v1/predict/multiclass/base64`
Version Base64 de l'endpoint multiclasse. Même format que `/predict/binary/base64`.

---

## 4. Codes d'erreur

| Code HTTP | Signification |
|---|---|
| `200` | Succès |
| `401` | Header `X-API-Key` manquant |
| `403` | API Key invalide |
| `413` | Image trop volumineuse (> 10MB) |
| `415` | Format d'image non supporté |
| `422` | Image corrompue / impossible à décoder |
| `429` | Trop de requêtes (limite : 60/minute par IP) |
| `500` | Erreur interne du serveur |

**Format d'erreur :**
```json
{
  "detail": "Description de l'erreur",
  "code": "INTERNAL_ERROR"
}
```

---

## 5. Classes des modèles

### Modèle binaire
| Classe | Description |
|---|---|
| `Benign` | Tumeur bénigne |
| `Malignant` | Tumeur maligne |

### Modèle multiclasse (8 classes BreaKHis)
| Classe | Type | Description |
|---|---|---|
| `Adenosis` | Bénin | Adénose |
| `Fibroadenoma` | Bénin | Fibroadénome |
| `FEA` | Bénin | Flat Epithelial Atypia |
| `LN` | Bénin | Lobular Neoplasia |
| `MC` | Malin | Mucinous Carcinoma |
| `PC` | Malin | Papillary Carcinoma |
| `PT` | Malin | Phyllodes Tumor |
| `TA` | Bénin | Tubular Adenoma |

---

## 6. Notes techniques

- **Preprocessing** : Les images sont redimensionnées en 200×200 et normalisées avec
  `mean=[0.804, 0.653, 0.774]` / `std=[0.092, 0.119, 0.091]` (stats calculées sur BreaKHis 40X).
- **Device** : CPU (HF Spaces tier gratuit). Latence estimée : ~500ms–2s par image.
- **Rate limit** : 60 requêtes/minute par IP.
- **Documentation interactive** : `https://TON_USERNAME-breast-cancer-api.hf.space/docs`
