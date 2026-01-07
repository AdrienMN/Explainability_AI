"""
Fonctions utilitaires pour l'application XAI
"""

import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import re


def detect_file_type(filename: str) -> Optional[str]:
    """
    Détecte le type de fichier (image ou audio) à partir de l'extension
    
    Args:
        filename: Nom du fichier
        
    Returns:
        'image', 'audio', ou None si non supporté
    """
    ext = Path(filename).suffix.lower()
    
    from utils.config import SUPPORTED_FORMATS
    
    if ext in SUPPORTED_FORMATS["image"]:
        return "image"
    elif ext in SUPPORTED_FORMATS["audio"]:
        return "audio"
    return None


def extract_ground_truth(filename: str, modality: str) -> Optional[str]:
    """
    Extrait la vérité terrain depuis le nom de fichier
    
    Args:
        filename: Nom du fichier
        modality: 'image' ou 'audio'
        
    Returns:
        Classe prédite ou None
    """
    filename_lower = filename.lower()
    
    if modality == "image":
        if "disease" in filename_lower and "no" not in filename_lower:
            return "disease"
        elif "no_disease" in filename_lower or "healthy" in filename_lower:
            return "no_disease"
    
    elif modality == "audio":
        if "fake" in filename_lower or "generated" in filename_lower:
            return "fake"
        elif "real" in filename_lower or "authentic" in filename_lower:
            return "real"
    
    return None


def compute_confusion_metrics(prediction: str, ground_truth: Optional[str]) -> dict:
    """
    Calcule les métriques de confusion
    
    Args:
        prediction: Classe prédite
        ground_truth: Classe réelle (peut être None)
        
    Returns:
        Dictionnaire avec TP, FP, FN, TN
    """
    if ground_truth is None:
        return {
            "tp": None,
            "fp": None,
            "fn": None,
            "tn": None,
            "status": "unknown"
        }
    
    is_correct = prediction == ground_truth
    is_positive_pred = prediction in ["disease", "fake"]
    is_positive_truth = ground_truth in ["disease", "fake"]
    
    if is_correct:
        if is_positive_pred:
            return {"tp": True, "fp": False, "fn": False, "tn": False, "status": "TP"}
        else:
            return {"tp": False, "fp": False, "fn": False, "tn": True, "status": "TN"}
    else:
        if is_positive_pred:
            return {"tp": False, "fp": True, "fn": False, "tn": False, "status": "FP"}
        else:
            return {"tp": False, "fp": False, "fn": True, "tn": False, "status": "FN"}


def normalize_array(arr: np.ndarray) -> np.ndarray:
    """
    Normalise un array numpy entre 0 et 1
    
    Args:
        arr: Array à normaliser
        
    Returns:
        Array normalisé
    """
    arr_min = arr.min()
    arr_max = arr.max()
    
    if arr_max - arr_min == 0:
        return np.zeros_like(arr)
    
    return (arr - arr_min) / (arr_max - arr_min)


def apply_colormap(heatmap: np.ndarray, cmap: str = "jet") -> np.ndarray:
    """
    Applique une colormap à une heatmap
    
    Args:
        heatmap: Heatmap en niveaux de gris
        cmap: Nom de la colormap matplotlib
        
    Returns:
        Image RGB
    """
    import matplotlib.cm as cm
    
    # Normaliser
    heatmap_norm = normalize_array(heatmap)
    
    # Appliquer colormap
    colormap = cm.get_cmap(cmap)
    colored = colormap(heatmap_norm)
    
    # Convertir en RGB (0-255)
    rgb = (colored[:, :, :3] * 255).astype(np.uint8)
    
    return rgb


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Superpose une heatmap sur une image
    
    Args:
        image: Image originale (RGB)
        heatmap: Heatmap (grayscale ou RGB)
        alpha: Transparence de la heatmap (0-1)
        
    Returns:
        Image avec overlay
    """
    # S'assurer que les dimensions correspondent
    if heatmap.shape[:2] != image.shape[:2]:
        import cv2
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Si heatmap est en grayscale, appliquer colormap
    if len(heatmap.shape) == 2:
        heatmap = apply_colormap(heatmap)
    
    # Convertir en float
    image_float = image.astype(float)
    heatmap_float = heatmap.astype(float)
    
    # Superposition
    overlay = alpha * heatmap_float + (1 - alpha) * image_float
    
    return overlay.astype(np.uint8)


def format_confidence(confidence: float) -> str:
    """
    Formate un score de confiance
    
    Args:
        confidence: Score entre 0 et 1
        
    Returns:
        String formaté avec pourcentage
    """
    return f"{confidence * 100:.2f}%"


def get_model_info(model_key: str, modality: str) -> dict:
    """
    Récupère les informations d'un modèle
    
    Args:
        model_key: Clé du modèle
        modality: 'image' ou 'audio'
        
    Returns:
        Dictionnaire d'informations
    """
    from utils.config import MODEL_CONFIGS
    
    return MODEL_CONFIGS.get(modality, {}).get(model_key, {})


def list_compatible_models(modality: str) -> List[str]:
    """
    Liste les modèles compatibles avec une modalité
    
    Args:
        modality: 'image' ou 'audio'
        
    Returns:
        Liste des clés de modèles compatibles
    """
    from utils.config import MODEL_CONFIGS
    
    return list(MODEL_CONFIGS.get(modality, {}).keys())


def validate_upload(file_obj, max_size_mb: int = 50) -> Tuple[bool, str]:
    """
    Valide un fichier uploadé
    
    Args:
        file_obj: Objet fichier Streamlit
        max_size_mb: Taille maximale en MB
        
    Returns:
        (is_valid, message)
    """
    if file_obj is None:
        return False, "Aucun fichier sélectionné"
    
    # Vérifier la taille
    file_size_mb = file_obj.size / (1024 * 1024)
    if file_size_mb > max_size_mb:
        return False, f"Fichier trop volumineux ({file_size_mb:.1f} MB). Maximum: {max_size_mb} MB"
    
    # Vérifier l'extension
    file_type = detect_file_type(file_obj.name)
    if file_type is None:
        return False, f"Format de fichier non supporté: {Path(file_obj.name).suffix}"
    
    return True, "Fichier valide"
