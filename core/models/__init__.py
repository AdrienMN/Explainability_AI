"""
Module de modèles de classification
"""

from .image_models import ImageClassificationModel
from .audio_models import AudioClassificationModel
from .model_registry import ModelRegistry, get_registry

__all__ = [
    'ImageClassificationModel',
    'AudioClassificationModel',
    'ModelRegistry',
    'get_registry'
]
