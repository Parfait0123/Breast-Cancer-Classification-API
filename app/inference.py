"""
Moteur d'inférence — logique partagée entre les deux endpoints.
"""

import torch
import torch.nn.functional as F

from app.model_arch import BreaKHisModel
from app.model_loader import DEVICE


@torch.inference_mode()
def run_inference(model: BreaKHisModel, tensor: torch.Tensor, class_labels: list[str]) -> dict:
    """
    Exécute une inférence et retourne la classe prédite + probabilités.

    Args:
        model:        Modèle chargé en mode eval
        tensor:       Tenseur (1, 3, H, W) déjà normalisé
        class_labels: Liste des noms de classes dans l'ordre des logits

    Returns:
        dict avec prediction, confidence, probabilities (et top3 si > 2 classes)
    """
    tensor = tensor.to(DEVICE)
    logits = model(tensor)                              # (1, num_classes)
    probs = F.softmax(logits, dim=1).squeeze(0)         # (num_classes,)

    probs_list = probs.cpu().tolist()
    probs_dict = {label: round(p, 6) for label, p in zip(class_labels, probs_list)}

    best_idx = int(probs.argmax())
    prediction = class_labels[best_idx]
    confidence = round(probs_list[best_idx], 6)

    result = {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probs_dict,
    }

    # Top-3 uniquement pour le modèle multiclasse
    if len(class_labels) > 2:
        sorted_pairs = sorted(zip(class_labels, probs_list), key=lambda x: x[1], reverse=True)
        result["top3"] = [
            {"label": lbl, "confidence": round(score, 6)}
            for lbl, score in sorted_pairs[:3]
        ]

    return result
