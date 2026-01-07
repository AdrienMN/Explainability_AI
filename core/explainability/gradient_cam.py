"""
Implémentation de Gradient-CAM pour l'explicabilité des CNN
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional


class GradientCAM:
    """
    Gradient-weighted Class Activation Mapping
    Visualise les régions importantes pour la décision du modèle
    """
    
    def __init__(self, model, target_layer=None):
        """
        Initialise Grad-CAM
        
        Args:
            model: Modèle PyTorch
            target_layer: Couche cible (None = dernière conv)
        """
        self.model = model.model if hasattr(model, 'model') else model
        self.target_layer = target_layer or self._find_target_layer()
        self.gradients = None
        self.activations = None
        
        # Enregistrer les hooks
        self._register_hooks()
    
    def _find_target_layer(self):
        """
        Trouve automatiquement la dernière couche convolutionnelle
        
        Returns:
            Module de la couche cible
        """
        # Parcourir en ordre inverse
        for module in reversed(list(self.model.modules())):
            if isinstance(module, torch.nn.Conv2d):
                return module
        
        raise ValueError("Aucune couche convolutionnelle trouvée")
    
    def _register_hooks(self):
        """Enregistre les hooks pour capturer activations et gradients"""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, int, float]:
        """
        Génère la CAM (Class Activation Map)
        
        Args:
            input_tensor: Tensor d'entrée (1, C, H, W)
            target_class: Classe cible (None = classe prédite)
            
        Returns:
            (heatmap, predicted_class, confidence)
        """
        self.model.eval()
        
        # Cloner l'input pour éviter les modifications inplace
        input_tensor = input_tensor.clone()
        input_tensor.requires_grad = True
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Déterminer la classe cible
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Calculer probabilités
        probs = F.softmax(output, dim=1)
        confidence = probs[0, target_class].item()
        
        # Backward pass sur la classe cible
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)
        
        # Calculer les poids (moyenne globale des gradients)
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        
        # Pondérer les activations
        weighted_activations = weights * self.activations
        
        # Sommer sur les canaux
        cam = weighted_activations.sum(dim=1).squeeze()
        
        # ReLU (ne garder que les contributions positives)
        cam = F.relu(cam)
        
        # Normaliser
        cam = cam.cpu().numpy()
        cam = self._normalize_cam(cam)
        
        return cam, target_class, confidence
    
    def _normalize_cam(self, cam: np.ndarray) -> np.ndarray:
        """
        Normalise la CAM entre 0 et 1
        
        Args:
            cam: CAM brute
            
        Returns:
            CAM normalisée
        """
        if cam.max() - cam.min() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam
    
    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Superpose la heatmap sur l'image originale
        
        Args:
            image: Image RGB (H, W, 3)
            heatmap: Heatmap (H', W')
            alpha: Transparence (0-1)
            colormap: Colormap OpenCV
            
        Returns:
            Image avec overlay
        """
        # Redimensionner heatmap à la taille de l'image
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convertir en uint8
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        
        # Appliquer colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Superposer
        overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
        
        return overlay
    
    def generate_multiple_cams(
        self,
        input_tensor: torch.Tensor,
        top_k: int = 3
    ) -> list:
        """
        Génère des CAMs pour les top-k classes
        
        Args:
            input_tensor: Tensor d'entrée
            top_k: Nombre de classes à visualiser
            
        Returns:
            Liste de (cam, class_idx, confidence)
        """
        self.model.eval()
        
        # Forward pass
        with torch.no_grad():
            output = self.model(input_tensor)
            probs = F.softmax(output, dim=1)
        
        # Top-k classes
        top_probs, top_classes = torch.topk(probs, top_k, dim=1)
        
        results = []
        for i in range(top_k):
            class_idx = top_classes[0, i].item()
            confidence = top_probs[0, i].item()
            
            cam, _, _ = self.generate_cam(input_tensor, target_class=class_idx)
            results.append((cam, class_idx, confidence))
        
        return results
    
    def __del__(self):
        """Nettoie les hooks lors de la destruction"""
        # Les hooks sont automatiquement nettoyés par PyTorch


class GradCAMPlusPlus(GradientCAM):
    """
    Version améliorée de Grad-CAM avec pondération avancée
    """
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, int, float]:
        """
        Génère la CAM avec Grad-CAM++
        
        Args:
            input_tensor: Tensor d'entrée
            target_class: Classe cible
            
        Returns:
            (heatmap, predicted_class, confidence)
        """
        self.model.eval()
        
        # Cloner l'input pour éviter les modifications inplace
        input_tensor = input_tensor.clone()
        input_tensor.requires_grad = True
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        probs = F.softmax(output, dim=1)
        confidence = probs[0, target_class].item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)
        
        # Calcul des poids Grad-CAM++
        gradients = self.gradients
        activations = self.activations
        
        # Calcul des alpha (pondérations)
        alpha_num = gradients.pow(2)
        alpha_denom = 2 * gradients.pow(2) + \
                      (activations * gradients.pow(3)).sum(dim=[2, 3], keepdim=True)
        
        alpha = alpha_num / (alpha_denom + 1e-8)
        
        # Poids pondérés
        weights = (alpha * F.relu(gradients)).sum(dim=[2, 3], keepdim=True)
        
        # CAM pondérée
        cam = (weights * activations).sum(dim=1).squeeze()
        cam = F.relu(cam)
        
        # Normaliser
        cam = cam.cpu().numpy()
        cam = self._normalize_cam(cam)
        
        return cam, target_class, confidence
