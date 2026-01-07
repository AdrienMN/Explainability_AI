"""
Wrapper pour les modèles de classification audio (via spectrogrammes)
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple
import numpy as np


class AudioClassificationModel:
    """Wrapper pour modèles de classification audio"""
    
    def __init__(self, model_name: str, num_classes: int = 2, device: str = 'cpu'):
        """
        Initialise le modèle audio
        
        Args:
            model_name: Nom du modèle ('mobilenet', 'vgg16')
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
        if self.model_name == 'mobilenet':
            model = models.mobilenet_v2(pretrained=False)
            # Modifier la dernière couche
            model.classifier[1] = nn.Linear(
                model.classifier[1].in_features,
                self.num_classes
            )
            
        elif self.model_name == 'vgg16':
            model = models.vgg16(pretrained=False)
            # Modifier la dernière couche
            model.classifier[6] = nn.Linear(4096, self.num_classes)
            
        else:
            raise ValueError(f"Modèle audio inconnu: {self.model_name}")
        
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
            elif isinstance(module, nn.ReLU6):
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
            print(f"Poids audio chargés depuis {weights_path}")
        except FileNotFoundError:
            print(f"Attention: Poids audio non trouvés à {weights_path}. Utilisation de poids aléatoires.")
    
    def predict(self, input_tensor: torch.Tensor) -> Tuple[int, float, np.ndarray]:
        """
        Effectue une prédiction
        
        Args:
            input_tensor: Tensor du spectrogramme (1, C, H, W)
            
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
    
    def get_feature_maps(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Extrait les feature maps de la dernière couche conv
        
        Args:
            input_tensor: Tensor d'entrée
            
        Returns:
            Feature maps
        """
        features = None
        
        def hook_fn(module, input, output):
            nonlocal features
            features = output
        
        # Identifier la dernière couche convolutionnelle
        if self.model_name == 'mobilenet':
            target_layer = self.model.features[-1]
        elif self.model_name == 'vgg16':
            target_layer = self.model.features[-1]
        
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
    
    def enable_training_mode(self):
        """Active le mode entraînement"""
        self.model.train()
    
    def enable_eval_mode(self):
        """Active le mode évaluation"""
        self.model.eval()
    
    def get_conv_layers(self):
        """
        Retourne les couches convolutionnelles
        
        Returns:
            Liste de couches
        """
        conv_layers = []
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append(module)
        return conv_layers
    
    def compute_activations(self, input_tensor: torch.Tensor, layer_idx: int = -1) -> torch.Tensor:
        """
        Calcule les activations pour une couche donnée
        
        Args:
            input_tensor: Tensor d'entrée
            layer_idx: Index de la couche (-1 = dernière)
            
        Returns:
            Activations
        """
        conv_layers = self.get_conv_layers()
        target_layer = conv_layers[layer_idx]
        
        activations = None
        
        def hook_fn(module, input, output):
            nonlocal activations
            activations = output
        
        handle = target_layer.register_forward_hook(hook_fn)
        
        with torch.no_grad():
            input_tensor = input_tensor.to(self.device)
            self.model(input_tensor)
        
        handle.remove()
        
        return activations
    
    def __repr__(self):
        return f"AudioClassificationModel(model={self.model_name}, classes={self.num_classes})"
