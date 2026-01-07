"""
Registre centralisé pour gérer tous les modèles disponibles
"""

from pathlib import Path
from typing import Optional, Dict, List
import torch

from .image_models import ImageClassificationModel
from .audio_models import AudioClassificationModel
from utils.config import MODEL_CONFIGS, MODELS_DIR


class ModelRegistry:
    """Gestionnaire centralisé des modèles"""
    
    def __init__(self):
        """Initialise le registre"""
        self._models = {}
        self._loaded_models = {}
    
    def register_model(
        self,
        model_key: str,
        modality: str,
        model_class,
        config: dict
    ):
        """
        Enregistre un modèle dans le registre
        
        Args:
            model_key: Clé unique du modèle
            modality: 'image' ou 'audio'
            model_class: Classe du modèle
            config: Configuration du modèle
        """
        full_key = f"{modality}_{model_key}"
        self._models[full_key] = {
            'model_key': model_key,
            'modality': modality,
            'class': model_class,
            'config': config
        }
    
    def load_model(
        self,
        model_key: str,
        modality: str,
        device: str = 'cpu'
    ):
        """
        Charge un modèle
        
        Args:
            model_key: Clé du modèle
            modality: 'image' ou 'audio'
            device: Device PyTorch
            
        Returns:
            Instance du modèle
        """
        full_key = f"{modality}_{model_key}"
        
        # Vérifier si déjà chargé
        if full_key in self._loaded_models:
            return self._loaded_models[full_key]
        
        # Récupérer info
        if full_key not in self._models:
            raise ValueError(f"Modèle non trouvé: {full_key}")
        
        model_info = self._models[full_key]
        config = model_info['config']
        
        # Créer instance
        num_classes = len(config['classes'])
        model = model_info['class'](
            model_name=model_key,
            num_classes=num_classes,
            device=device
        )
        
        # Charger poids si disponibles
        weights_path = MODELS_DIR / modality / config['weights']
        if weights_path.exists():
            model.load_weights(str(weights_path))
        else:
            print(f"⚠️ Poids non trouvés pour {model_key}. Utilisation de poids aléatoires.")
        
        # Cacher pour réutilisation
        self._loaded_models[full_key] = model
        
        return model
    
    def get_model_info(self, model_key: str, modality: str) -> Dict:
        """
        Récupère les informations d'un modèle
        
        Args:
            model_key: Clé du modèle
            modality: 'image' ou 'audio'
            
        Returns:
            Dictionnaire d'informations
        """
        full_key = f"{modality}_{model_key}"
        if full_key in self._models:
            return self._models[full_key]['config']
        return {}
    
    def list_models(self, modality: Optional[str] = None) -> List[str]:
        """
        Liste les modèles disponibles
        
        Args:
            modality: Filtrer par modalité (None = tous)
            
        Returns:
            Liste de clés de modèles
        """
        if modality is None:
            return [info['model_key'] for info in self._models.values()]
        else:
            return [
                info['model_key']
                for key, info in self._models.items()
                if info['modality'] == modality
            ]
    
    def get_classes(self, model_key: str, modality: str) -> List[str]:
        """
        Récupère les classes d'un modèle
        
        Args:
            model_key: Clé du modèle
            modality: 'image' ou 'audio'
            
        Returns:
            Liste de noms de classes
        """
        info = self.get_model_info(model_key, modality)
        return info.get('classes', [])
    
    def is_model_available(self, model_key: str, modality: str) -> bool:
        """
        Vérifie si un modèle est disponible
        
        Args:
            model_key: Clé du modèle
            modality: 'image' ou 'audio'
            
        Returns:
            True si disponible
        """
        full_key = f"{modality}_{model_key}"
        return full_key in self._models
    
    def unload_model(self, model_key: str, modality: str):
        """
        Décharge un modèle de la mémoire
        
        Args:
            model_key: Clé du modèle
            modality: 'image' ou 'audio'
        """
        full_key = f"{modality}_{model_key}"
        if full_key in self._loaded_models:
            del self._loaded_models[full_key]
            torch.cuda.empty_cache()  # Libérer mémoire GPU si applicable
    
    def unload_all(self):
        """Décharge tous les modèles"""
        self._loaded_models.clear()
        torch.cuda.empty_cache()


# Créer instance globale du registre
registry = ModelRegistry()

# Enregistrer les modèles images
for model_key, config in MODEL_CONFIGS['image'].items():
    registry.register_model(
        model_key=model_key,
        modality='image',
        model_class=ImageClassificationModel,
        config=config
    )

# Enregistrer les modèles audio
for model_key, config in MODEL_CONFIGS['audio'].items():
    registry.register_model(
        model_key=model_key,
        modality='audio',
        model_class=AudioClassificationModel,
        config=config
    )


def get_registry() -> ModelRegistry:
    """Retourne l'instance du registre"""
    return registry
