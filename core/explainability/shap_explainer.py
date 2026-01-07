"""
Implémentation de SHAP (SHapley Additive exPlanations)
"""

import numpy as np
import torch
import shap
from typing import Tuple, Optional
import cv2
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image


class SHAPExplainer:
    """
    SHAP pour l'explicabilité basée sur la théorie des jeux
    Calcule les valeurs de Shapley pour attribution des features
    """
    
    def __init__(
        self,
        model,
        background_samples: Optional[np.ndarray] = None,
        num_background: int = 50
    ):
        """
        Initialise SHAP
        
        Args:
            model: Modèle de classification
            background_samples: Échantillons de fond (peut être None)
            num_background: Nombre d'échantillons de fond à générer
        """
        self.model = model
        self.num_background = num_background
        self.background_samples = background_samples
        self.explainer = None
    
    def _prepare_model_function(self):
        """
        Prépare la fonction de prédiction pour SHAP
        
        Returns:
            Fonction de prédiction
        """
        def predict_fn(x):
            """
            Fonction de prédiction compatible SHAP
            
            Args:
                x: Batch d'images en numpy (N, H, W, C) ou tensors
            """
            if isinstance(x, np.ndarray):
                # Convertir numpy en tensors
                if x.ndim == 3:
                    x = x[np.newaxis, ...]
                
                batch = []
                for img in x:
                    # Normaliser et convertir
                    if img.max() > 1.0:
                        img = img / 255.0
                    
                    tensor = torch.from_numpy(img).float()
                    tensor = tensor.permute(2, 0, 1)  # HWC -> CHW
                    
                    # Normalisation ImageNet
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    tensor = (tensor - mean) / std
                    
                    batch.append(tensor)
                
                batch_tensor = torch.stack(batch)
            else:
                batch_tensor = x
            
            # Prédiction
            with torch.no_grad():
                if hasattr(self.model, 'model'):
                    outputs = self.model.model(batch_tensor)
                else:
                    outputs = self.model(batch_tensor)
                
                probs = torch.softmax(outputs, dim=1)
            
            return probs.cpu().numpy()
        
        return predict_fn
    
    def initialize_explainer(self, image_shape: Tuple[int, int, int]):
        """
        Initialise l'explainer SHAP avec des données de fond
        
        Args:
            image_shape: Forme de l'image (H, W, C)
        """
        # Générer des échantillons de fond si nécessaire
        if self.background_samples is None:
            self.background_samples = np.random.rand(
                self.num_background,
                *image_shape
            ).astype(np.float32) * 255.0  # Format 0-255
        
        # Préparer la fonction de prédiction
        predict_fn = self._prepare_model_function()
        
        # Vérifier que predict_fn est bien une fonction
        if not callable(predict_fn):
            raise ValueError("predict_fn must be a callable function")
        
        try:
            # Option 1: Utiliser Partition explainer (plus stable)
            masker = shap.maskers.Image("inpaint_telea", image_shape)
            self.explainer = shap.Explainer(
                predict_fn,
                masker,
                algorithm='partition',
                output_names=None
            )
        except Exception as e:
            print(f"Erreur lors de l'initialisation de Partition explainer: {e}")
            try:
                # Option 2: Fallback vers Permutation
                masker = shap.maskers.Image("blur(128,128)", image_shape)
                self.explainer = shap.Explainer(
                    predict_fn,
                    masker,
                    algorithm='auto'
                )
            except Exception as e2:
                print(f"Erreur lors de l'initialisation de Permutation explainer: {e2}")
                # Option 3: Utiliser un masker simple
                self.explainer = None
                print("SHAP explainer non initialisé, utilisera méthode fallback")
    
    def explain(
        self,
        image: np.ndarray,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Génère une explication SHAP
        
        Args:
            image: Image RGB (H, W, C)
            target_class: Classe cible (None = classe prédite)
            
        Returns:
            (shap_values, métadonnées)
        """
        # Initialiser si nécessaire
        if self.explainer is None:
            self.initialize_explainer(image.shape)
        
        # Normaliser l'image
        if image.max() > 1.0:
            image_norm = image.astype(np.float32) / 255.0
        else:
            image_norm = image.astype(np.float32)
        
        # Déterminer la classe cible d'abord si nécessaire
        if target_class is None:
            predict_fn = self._prepare_model_function()
            probs = predict_fn(image_norm[np.newaxis, ...])
            target_class = np.argmax(probs[0])
        
        # Si l'explainer n'a pas pu être initialisé, utiliser fallback immédiatement
        if self.explainer is None:
            print("SHAP explainer non disponible, utilisation de la méthode fallback")
            return self._fallback_explanation(image_norm, target_class)
        
        # Calculer valeurs SHAP
        try:
            # S'assurer que l'image est dans le bon format (0-255 pour SHAP)
            image_input = (image_norm * 255.0).astype(np.uint8)
            
            shap_values = self.explainer(
                image_input[np.newaxis, ...],
                max_evals=500
            )
            
            # Extraire les valeurs pour la classe cible
            if hasattr(shap_values, 'values'):
                # Format nouveau de shap (Explanation object)
                if shap_values.values.ndim == 5:
                    # Format (batch, height, width, channels, classes)
                    values = shap_values.values[0, :, :, :, target_class]
                else:
                    # Format (batch, height, width, channels)
                    values = shap_values.values[0]
            else:
                # Format ancien (array)
                if isinstance(shap_values, list):
                    values = shap_values[target_class][0]
                else:
                    values = shap_values[0]
            
            # Créer heatmap
            heatmap = np.abs(values).sum(axis=2)  # Sommer sur les canaux RGB
            heatmap = self._normalize_heatmap(heatmap)
            
            metadata = {
                'target_class': target_class,
                'base_values': shap_values.base_values if hasattr(shap_values, 'base_values') else None,
                'raw_values': values
            }
            
        except Exception as e:
            # Fallback : utiliser une approche simplifiée
            print(f"Erreur SHAP, fallback vers méthode simplifiée: {e}")
            import traceback
            traceback.print_exc()
            
            return self._fallback_explanation(image_norm, target_class)
        
        return heatmap, metadata
    
    def _fallback_explanation(
        self,
        image_norm: np.ndarray,
        target_class: int
    ) -> Tuple[np.ndarray, dict]:
        """
        Méthode de fallback pour générer une explication simple
        
        Args:
            image_norm: Image normalisée (0-1)
            target_class: Classe cible
            
        Returns:
            (heatmap, métadonnées)
        """
        predict_fn = self._prepare_model_function()
        
        # Calculer l'importance en perturbant l'image
        base_pred = predict_fn(image_norm[np.newaxis, ...])[0, target_class]
        
        # Créer une heatmap basée sur l'occlusion
        h, w = image_norm.shape[:2]
        patch_size = 16
        heatmap = np.zeros((h, w))
        
        for i in range(0, h, patch_size):
            for j in range(0, w, patch_size):
                # Créer une copie avec occlusion
                occluded = image_norm.copy()
                occluded[i:i+patch_size, j:j+patch_size] = 0
                
                # Prédire
                pred = predict_fn(occluded[np.newaxis, ...])[0, target_class]
                
                # Différence = importance
                importance = abs(base_pred - pred)
                heatmap[i:i+patch_size, j:j+patch_size] = importance
        
        heatmap = self._normalize_heatmap(heatmap)
        
        metadata = {
            'target_class': target_class,
            'method': 'fallback-occlusion',
            'base_values': None,
            'raw_values': None
        }
        
        return heatmap, metadata
    
    def _normalize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """
        Normalise une heatmap entre 0 et 1
        
        Args:
            heatmap: Heatmap brute
            
        Returns:
            Heatmap normalisée
        """
        if heatmap.max() - heatmap.min() > 0:
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        return heatmap
    
    def visualize_shap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Visualise les valeurs SHAP sur l'image
        
        Args:
            image: Image originale
            heatmap: Heatmap SHAP
            alpha: Transparence
            
        Returns:
            Image avec overlay
        """
        # Assurer que l'image est uint8
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Redimensionner heatmap si nécessaire
        if heatmap.shape != image.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convertir heatmap en couleur
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_HOT)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
        
        return overlay
    
    def plot_shap_summary(
        self,
        shap_values,
        feature_names: list = None
    ) -> Image.Image:
        """
        Crée un summary plot SHAP
        
        Args:
            shap_values: Valeurs SHAP
            feature_names: Noms des features
            
        Returns:
            Image du plot
        """
        fig = plt.figure(figsize=(10, 6))
        
        shap.summary_plot(
            shap_values,
            feature_names=feature_names,
            show=False
        )
        
        # Convertir en image
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        plt.close(fig)
        
        return img
    
    def compute_feature_importance(
        self,
        shap_values: np.ndarray
    ) -> np.ndarray:
        """
        Calcule l'importance globale des features
        
        Args:
            shap_values: Valeurs SHAP
            
        Returns:
            Importances moyennes
        """
        # Valeur absolue et moyenne
        importance = np.abs(shap_values).mean(axis=(0, 1))
        
        return importance
    
    def generate_waterfall_plot(
        self,
        shap_values,
        max_display: int = 10
    ) -> Image.Image:
        """
        Crée un waterfall plot pour une prédiction
        
        Args:
            shap_values: Valeurs SHAP
            max_display: Nombre max de features à afficher
            
        Returns:
            Image du plot
        """
        fig = plt.figure(figsize=(10, 6))
        
        shap.plots.waterfall(
            shap_values[0],
            max_display=max_display,
            show=False
        )
        
        # Convertir en image
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        plt.close(fig)
        
        return img


class DeepSHAP(SHAPExplainer):
    """
    Version DeepSHAP optimisée pour les réseaux profonds
    Plus rapide que le SHAP standard
    """
    
    def initialize_explainer(self, image_shape: Tuple[int, int, int]):
        """
        Initialise DeepSHAP
        
        Args:
            image_shape: Forme de l'image
        """
        if self.background_samples is None:
            self.background_samples = np.random.rand(
                self.num_background,
                *image_shape
            ).astype(np.float32)
        
        # Convertir en tensors
        background_tensors = []
        for img in self.background_samples:
            if img.max() > 1.0:
                img = img / 255.0
            
            tensor = torch.from_numpy(img).float()
            tensor = tensor.permute(2, 0, 1)
            
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            tensor = (tensor - mean) / std
            
            background_tensors.append(tensor)
        
        background_batch = torch.stack(background_tensors)
        
        # Créer DeepExplainer
        model = self.model.model if hasattr(self.model, 'model') else self.model
        self.explainer = shap.DeepExplainer(
            model,
            background_batch
        )
    
    def explain(
        self,
        image: np.ndarray,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Génère une explication avec DeepSHAP
        
        Args:
            image: Image RGB
            target_class: Classe cible
            
        Returns:
            (heatmap, métadonnées)
        """
        if self.explainer is None:
            self.initialize_explainer(image.shape)
        
        # Préparer l'image
        if image.max() > 1.0:
            image_norm = image.astype(np.float32) / 255.0
        else:
            image_norm = image.astype(np.float32)
        
        tensor = torch.from_numpy(image_norm).float()
        tensor = tensor.permute(2, 0, 1)
        
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        tensor = tensor.unsqueeze(0)
        
        # Calculer valeurs SHAP
        shap_values = self.explainer.shap_values(tensor)
        
        # Déterminer classe
        if target_class is None:
            with torch.no_grad():
                model = self.model.model if hasattr(self.model, 'model') else self.model
                outputs = model(tensor)
                target_class = outputs.argmax(dim=1).item()
        
        # Extraire valeurs pour la classe
        if isinstance(shap_values, list):
            values = shap_values[target_class][0]
        else:
            values = shap_values[0]
        
        # Convertir en heatmap
        if isinstance(values, torch.Tensor):
            values = values.cpu().numpy()
        
        heatmap = np.abs(values).sum(axis=0)  # Sommer sur les canaux
        heatmap = self._normalize_heatmap(heatmap)
        
        metadata = {
            'target_class': target_class,
            'method': 'DeepSHAP'
        }
        
        return heatmap, metadata