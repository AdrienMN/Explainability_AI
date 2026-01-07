"""
Wrapper pour les modèles de classification d'images
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple, List
import numpy as np


class ImageClassificationModel:
    """Wrapper pour modèles de classification d'images"""
    
    def __init__(self, model_name: str, num_classes: int = 2, device: str = 'cpu'):
        """
        Initialise le modèle
        
        Args:
            model_name: Nom du modèle ('alexnet', 'densenet')
            num_classes: Nombre de classes
            device: Device PyTorch
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.model = self._build_model()
        self.model.to(self.device)
        self.model.eval()
    
    def _build_model(self) -> nn.Module:
        """
        Construit l'architecture du modèle
        
        Returns:
            Modèle PyTorch
        """
        if self.model_name == 'alexnet':
            model = models.alexnet(pretrained=False)
            # Modifier la dernière couche
            model.classifier[6] = nn.Linear(4096, self.num_classes)
            
        elif self.model_name == 'densenet':
            model = models.densenet121(pretrained=False)
            # Modifier la dernière couche
            num_ftrs = model.classifier.in_features
            model.classifier = nn.Linear(num_ftrs, self.num_classes)
            
        else:
            raise ValueError(f"Modèle inconnu: {self.model_name}")
        
        # Désactiver les opérations inplace pour éviter les conflits avec les hooks
        self._disable_inplace_operations(model)
        
        return model
    
    def _disable_inplace_operations(self, model: nn.Module):
        """
        Désactive les opérations inplace dans le modèle
        
        Args:
            model: Modèle PyTorch
        """
        for module in model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False
            elif isinstance(module, nn.LeakyReLU):
                module.inplace = False
            elif isinstance(module, nn.ELU):
                module.inplace = False
    
    def load_weights(self, weights_path: str):
        """
        Charge les poids pré-entraînés
        
        Args:
            weights_path: Chemin vers les poids
        """
        try:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"Poids chargés depuis {weights_path}")
        except FileNotFoundError:
            print(f"Attention: Poids non trouvés à {weights_path}. Utilisation de poids aléatoires.")
    
    def predict(self, input_tensor: torch.Tensor) -> Tuple[int, float, np.ndarray]:
        """
        Effectue une prédiction
        
        Args:
            input_tensor: Tensor d'entrée (1, C, H, W)
            
        Returns:
            (classe_prédite, confiance, probabilités)
        """
        with torch.no_grad():
            input_tensor = input_tensor.to(self.device)
            outputs = self.model(input_tensor)
            
            # Softmax pour probabilités
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
            
            return (
                predicted.item(),
                confidence.item(),
                probs.cpu().numpy()[0]
            )
    
    def get_feature_maps(self, input_tensor: torch.Tensor, layer_name: str = None) -> torch.Tensor:
        """
        Extrait les feature maps d'une couche
        
        Args:
            input_tensor: Tensor d'entrée
            layer_name: Nom de la couche (None = dernière conv)
            
        Returns:
            Feature maps
        """
        features = None
        
        def hook_fn(module, input, output):
            nonlocal features
            features = output
        
        # Identifier la couche cible
        if self.model_name == 'alexnet':
            target_layer = self.model.features[-1]  # Dernière conv
        elif self.model_name == 'densenet':
            target_layer = self.model.features[-1]  # Dernière dense block
        
        # Enregistrer hook
        handle = target_layer.register_forward_hook(hook_fn)
        
        # Forward pass
        with torch.no_grad():
            input_tensor = input_tensor.to(self.device)
            self.model(input_tensor)
        
        # Retirer hook
        handle.remove()
        
        return features
    
    def get_gradients(self, input_tensor: torch.Tensor, target_class: int = None) -> torch.Tensor:
        """
        Calcule les gradients par rapport à l'entrée
        
        Args:
            input_tensor: Tensor d'entrée
            target_class: Classe cible (None = classe prédite)
            
        Returns:
            Gradients
        """
        # Cloner pour éviter les modifications inplace
        input_tensor = input_tensor.clone().to(self.device)
        input_tensor.requires_grad = True
        
        # Forward pass
        outputs = self.model(input_tensor)
        
        # Utiliser la classe prédite si non spécifiée
        if target_class is None:
            target_class = outputs.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        outputs[0, target_class].backward()
        
        return input_tensor.grad
    
    def get_layer_names(self) -> List[str]:
        """
        Liste les noms des couches
        
        Returns:
            Liste de noms
        """
        return [name for name, _ in self.model.named_modules()]
    
    def __repr__(self):
        return f"ImageClassificationModel(model={self.model_name}, classes={self.num_classes})"


class ModelEnsemble:
    """Ensemble de modèles pour prédictions robustes"""
    
    def __init__(self, models: List[ImageClassificationModel]):
        """
        Initialise l'ensemble
        
        Args:
            models: Liste de modèles
        """
        self.models = models
    
    def predict(self, input_tensor: torch.Tensor) -> Tuple[int, float, np.ndarray]:
        """
        Prédiction par vote majoritaire
        
        Args:
            input_tensor: Tensor d'entrée
            
        Returns:
            (classe, confiance_moyenne, probs_moyennes)
        """
        all_probs = []
        
        for model in self.models:
            _, _, probs = model.predict(input_tensor)
            all_probs.append(probs)
        
        # Moyenne des probabilités
        avg_probs = np.mean(all_probs, axis=0)
        predicted_class = np.argmax(avg_probs)
        confidence = avg_probs[predicted_class]
        
        return predicted_class, confidence, avg_probs
