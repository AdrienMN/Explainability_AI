"""
Implémentation de LIME (Local Interpretable Model-agnostic Explanations)
"""

import numpy as np
import torch
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from skimage.segmentation import mark_boundaries
import cv2
from typing import Tuple, Callable


class LIMEExplainer:
    """
    LIME pour l'explicabilité des modèles de classification
    Explique les prédictions en perturbant localement l'entrée
    """
    
    def __init__(
        self,
        model,
        num_samples: int = 1000,
        num_features: int = 10,
        hide_color: int = 0
    ):
        """
        Initialise LIME
        
        Args:
            model: Modèle de classification
            num_samples: Nombre d'échantillons pour perturbation
            num_features: Nombre de features à afficher
            hide_color: Couleur pour masquer les superpixels (0=noir, 1=gris)
        """
        self.model = model
        self.num_samples = num_samples
        self.num_features = num_features
        self.hide_color = hide_color
        
        # Créer l'explainer LIME
        self.explainer = lime_image.LimeImageExplainer()
    
    def _predict_fn(self, images: np.ndarray) -> np.ndarray:
        """
        Fonction de prédiction pour LIME
        
        Args:
            images: Batch d'images (N, H, W, C)
            
        Returns:
            Probabilités (N, num_classes)
        """
        batch_probs = []
        
        for img in images:
            # Convertir en tensor
            img_tensor = torch.from_numpy(img).float()
            img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
            
            # Normalisation ImageNet
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_tensor = (img_tensor / 255.0 - mean) / std
            
            # Ajouter dimension batch
            img_tensor = img_tensor.unsqueeze(0)
            
            # Prédiction
            if hasattr(self.model, 'predict'):
                _, _, probs = self.model.predict(img_tensor)
            else:
                with torch.no_grad():
                    output = self.model(img_tensor)
                    probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            
            batch_probs.append(probs)
        
        return np.array(batch_probs)
    
    def explain(
        self,
        image: np.ndarray,
        top_labels: int = 2,
        positive_only: bool = True
    ) -> Tuple[np.ndarray, dict]:
        """
        Génère une explication LIME
        
        Args:
            image: Image RGB (H, W, 3) en uint8
            top_labels: Nombre de classes à expliquer
            positive_only: Montrer seulement les contributions positives
            
        Returns:
            (image_expliquée, métadonnées)
        """
        # Normaliser l'image entre 0 et 1 si nécessaire
        if image.max() > 1.0:
            image_norm = image.astype(np.float32) / 255.0
        else:
            image_norm = image.astype(np.float32)
        
        # Générer l'explication
        explanation = self.explainer.explain_instance(
            image_norm,
            self._predict_fn,
            top_labels=top_labels,
            hide_color=self.hide_color,
            num_samples=self.num_samples,
            segmentation_fn=SegmentationAlgorithm('quickshift', 
                                                   kernel_size=4,
                                                   max_dist=200, 
                                                   ratio=0.2)
        )
        
        # Extraire les informations
        top_label = explanation.top_labels[0]
        
        # Créer le masque d'explication
        temp, mask = explanation.get_image_and_mask(
            top_label,
            positive_only=positive_only,
            num_features=self.num_features,
            hide_rest=False
        )
        
        # Créer visualisation avec boundaries
        img_boundry = mark_boundaries(temp, mask)
        img_boundry = (img_boundry * 255).astype(np.uint8)
        
        # Métadonnées
        metadata = {
            'top_label': top_label,
            'num_features': self.num_features,
            'num_samples': self.num_samples,
            'segments': mask
        }
        
        return img_boundry, metadata
    
    def explain_with_heatmap(
        self,
        image: np.ndarray,
        target_class: int = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Génère une heatmap d'importance des régions
        
        Args:
            image: Image RGB
            target_class: Classe cible (None = top classe)
            
        Returns:
            (heatmap, overlay)
        """
        # Normaliser
        if image.max() > 1.0:
            image_norm = image.astype(np.float32) / 255.0
        else:
            image_norm = image.astype(np.float32)
        
        # Explication
        explanation = self.explainer.explain_instance(
            image_norm,
            self._predict_fn,
            top_labels=5,
            hide_color=self.hide_color,
            num_samples=self.num_samples
        )
        
        # Classe cible
        if target_class is None:
            target_class = explanation.top_labels[0]
        
        # Obtenir masque
        _, mask = explanation.get_image_and_mask(
            target_class,
            positive_only=False,
            num_features=self.num_features,
            hide_rest=False
        )
        
        # Créer heatmap
        heatmap = self._mask_to_heatmap(mask, explanation, target_class)
        
        # Overlay
        overlay = self._create_overlay(image, heatmap)
        
        return heatmap, overlay
    
    def _mask_to_heatmap(
        self,
        mask: np.ndarray,
        explanation,
        target_class: int
    ) -> np.ndarray:
        """
        Convertit un masque LIME en heatmap
        
        Args:
            mask: Masque de segmentation
            explanation: Objet d'explication LIME
            target_class: Classe cible
            
        Returns:
            Heatmap normalisée
        """
        # Obtenir les poids des segments
        segments = np.unique(mask)
        heatmap = np.zeros_like(mask, dtype=float)
        
        # Récupérer les poids locaux
        local_exp = dict(explanation.local_exp[target_class])
        
        # Mapper les poids sur les segments
        for segment_id in segments:
            if segment_id in local_exp:
                weight = local_exp[segment_id]
                heatmap[mask == segment_id] = weight
        
        # Normaliser
        if heatmap.max() - heatmap.min() > 0:
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        
        return heatmap
    
    def _create_overlay(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Crée un overlay de la heatmap sur l'image
        
        Args:
            image: Image originale
            heatmap: Heatmap d'importance
            alpha: Transparence
            
        Returns:
            Image avec overlay
        """
        # Convertir heatmap en couleur
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Assurer que l'image est uint8
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Superposer
        overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
        
        return overlay
    
    def compare_predictions(
        self,
        image: np.ndarray,
        num_classes: int = 3
    ) -> dict:
        """
        Compare les explications pour plusieurs classes
        
        Args:
            image: Image RGB
            num_classes: Nombre de classes à comparer
            
        Returns:
            Dictionnaire d'explications par classe
        """
        if image.max() > 1.0:
            image_norm = image.astype(np.float32) / 255.0
        else:
            image_norm = image.astype(np.float32)
        
        # Explication
        explanation = self.explainer.explain_instance(
            image_norm,
            self._predict_fn,
            top_labels=num_classes,
            hide_color=self.hide_color,
            num_samples=self.num_samples
        )
        
        results = {}
        for label in explanation.top_labels[:num_classes]:
            temp, mask = explanation.get_image_and_mask(
                label,
                positive_only=True,
                num_features=self.num_features,
                hide_rest=False
            )
            
            img_boundry = mark_boundaries(temp, mask)
            img_boundry = (img_boundry * 255).astype(np.uint8)
            
            results[label] = {
                'image': img_boundry,
                'mask': mask
            }
        
        return results


class LIMETabular:
    """
    LIME pour données tabulaires (features audio par exemple)
    """
    
    def __init__(self, model, feature_names: list, class_names: list):
        """
        Initialise LIME tabulaire
        
        Args:
            model: Modèle de classification
            feature_names: Noms des features
            class_names: Noms des classes
        """
        from lime.lime_tabular import LimeTabularExplainer
        
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.explainer = None  # Sera initialisé avec des données d'entraînement
    
    def fit(self, training_data: np.ndarray):
        """
        Initialise l'explainer avec des données d'entraînement
        
        Args:
            training_data: Données d'entraînement (N, num_features)
        """
        from lime.lime_tabular import LimeTabularExplainer
        
        self.explainer = LimeTabularExplainer(
            training_data,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode='classification'
        )
    
    def explain(self, instance: np.ndarray, num_features: int = 10):
        """
        Explique une prédiction
        
        Args:
            instance: Instance à expliquer
            num_features: Nombre de features à montrer
            
        Returns:
            Explication LIME
        """
        if self.explainer is None:
            raise ValueError("L'explainer doit être initialisé avec fit() d'abord")
        
        def predict_fn(X):
            # Adapter selon votre modèle
            return self.model.predict_proba(X)
        
        explanation = self.explainer.explain_instance(
            instance,
            predict_fn,
            num_features=num_features
        )
        
        return explanation
