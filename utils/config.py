"""
Configuration centralisée pour l'application XAI Multimodale
"""

import os
from pathlib import Path

# Chemins de base
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
AUDIO_DIR = DATA_DIR / "audio"
IMAGES_DIR = DATA_DIR / "images"

# Créer les répertoires s'ils n'existent pas
for directory in [DATA_DIR, MODELS_DIR, AUDIO_DIR, IMAGES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Configuration des modèles
MODEL_CONFIGS = {
    "image": {
        "alexnet": {
            "name": "AlexNet",
            "input_size": (224, 224),
            "classes": ["disease", "no_disease"],
            "weights": "alexnet_weights.pth"
        },
        "densenet": {
            "name": "DenseNet121",
            "input_size": (224, 224),
            "classes": ["disease", "no_disease"],
            "weights": "densenet_weights.pth"
        }
    },
    "audio": {
        "mobilenet": {
            "name": "MobileNetV2",
            "input_size": (224, 224),
            "classes": ["real", "fake"],
            "weights": "mobilenet_audio_weights.pth"
        },
        "vgg16": {
            "name": "VGG16",
            "input_size": (224, 224),
            "classes": ["real", "fake"],
            "weights": "vgg16_audio_weights.pth"
        }
    }
}

# Configuration des méthodes XAI
XAI_METHODS = {
    "gradcam": {
        "name": "Gradient-CAM",
        "description": "Visualisation des régions importantes via gradients",
        "supports": ["image", "audio"]
    },
    "lime": {
        "name": "LIME",
        "description": "Approximation locale interprétable",
        "supports": ["image", "audio"]
    },
    "shap": {
        "name": "SHAP",
        "description": "Valeurs de Shapley pour attribution",
        "supports": ["image", "audio"]
    }
}

# Configuration audio
AUDIO_CONFIG = {
    "sample_rate": 22050,
    "n_mels": 128,
    "n_fft": 2048,
    "hop_length": 512,
    "duration": 3.0  # secondes
}

# Configuration Streamlit
STREAMLIT_CONFIG = {
    "page_title": "Plateforme XAI Multimodale",
    "page_icon": "🔍",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Formats supportés
SUPPORTED_FORMATS = {
    "image": [".jpg", ".jpeg", ".png", ".bmp"],
    "audio": [".wav", ".mp3", ".flac", ".ogg"]
}

# Configuration des couleurs pour visualisation
COLORS = {
    "primary": "#1f77b4",
    "secondary": "#ff7f0e",
    "success": "#2ca02c",
    "danger": "#d62728",
    "warning": "#ff9800",
    "info": "#17a2b8"
}
