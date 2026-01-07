"""
Module de traitement d'images pour les modèles de classification
"""

import numpy as np
from PIL import Image
import cv2
from typing import Tuple, Optional
import torch
from torchvision import transforms


class ImageProcessor:
    """Classe pour le prétraitement d'images"""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialise le processeur d'images
        
        Args:
            target_size: Dimensions cibles (height, width)
        """
        self.target_size = target_size
        
        # Transformations standard pour PyTorch
        self.transform = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Transformation sans normalisation (pour visualisation)
        self.transform_viz = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor()
        ])
    
    def load_image(self, file_obj) -> Image.Image:
        """
        Charge une image depuis un objet fichier
        
        Args:
            file_obj: Objet fichier (Streamlit uploaded file ou path)
            
        Returns:
            Image PIL
        """
        if isinstance(file_obj, str):
            return Image.open(file_obj).convert('RGB')
        else:
            return Image.open(file_obj).convert('RGB')
    
    def preprocess_for_model(self, image: Image.Image) -> torch.Tensor:
        """
        Prépare l'image pour l'inférence
        
        Args:
            image: Image PIL
            
        Returns:
            Tensor PyTorch prêt pour le modèle
        """
        tensor = self.transform(image)
        # Ajouter dimension batch
        return tensor.unsqueeze(0)
    
    def preprocess_for_visualization(self, image: Image.Image) -> np.ndarray:
        """
        Prépare l'image pour la visualisation
        
        Args:
            image: Image PIL
            
        Returns:
            Array numpy RGB (H, W, 3)
        """
        image_resized = image.resize(self.target_size)
        return np.array(image_resized)
    
    def tensor_to_image(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Convertit un tensor en image visualisable
        
        Args:
            tensor: Tensor PyTorch (C, H, W) ou (1, C, H, W)
            
        Returns:
            Array numpy RGB
        """
        # Retirer dimension batch si présente
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        
        # Dénormaliser
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
        tensor = tensor * std + mean
        tensor = torch.clamp(tensor, 0, 1)
        
        # Convertir en numpy (H, W, C)
        img = tensor.permute(1, 2, 0).cpu().numpy()
        img = (img * 255).astype(np.uint8)
        
        return img
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Redimensionne une image
        
        Args:
            image: Image numpy
            target_size: Dimensions cibles (height, width)
            
        Returns:
            Image redimensionnée
        """
        return cv2.resize(image, (target_size[1], target_size[0]))
    
    def create_thumbnail(self, image: Image.Image, max_size: int = 300) -> Image.Image:
        """
        Crée une miniature de l'image
        
        Args:
            image: Image PIL
            max_size: Dimension maximale
            
        Returns:
            Miniature
        """
        image_copy = image.copy()
        image_copy.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return image_copy
    
    def apply_gaussian_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        Applique un flou gaussien
        
        Args:
            image: Image numpy
            kernel_size: Taille du kernel (impair)
            
        Returns:
            Image floutée
        """
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def enhance_contrast(self, image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """
        Améliore le contraste avec CLAHE
        
        Args:
            image: Image numpy RGB
            clip_limit: Limite de clippage
            
        Returns:
            Image avec contraste amélioré
        """
        # Convertir en LAB
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Appliquer CLAHE sur le canal L
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Recombiner
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        
        return rgb_enhanced
    
    def create_grid(self, images: list, grid_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Crée une grille d'images
        
        Args:
            images: Liste d'images numpy
            grid_size: (rows, cols), auto si None
            
        Returns:
            Grille d'images
        """
        n_images = len(images)
        
        if grid_size is None:
            # Calculer automatiquement
            cols = int(np.ceil(np.sqrt(n_images)))
            rows = int(np.ceil(n_images / cols))
            grid_size = (rows, cols)
        
        rows, cols = grid_size
        h, w = images[0].shape[:2]
        
        # Créer grille vide
        grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        
        for idx, img in enumerate(images):
            if idx >= rows * cols:
                break
            
            row = idx // cols
            col = idx % cols
            
            # Redimensionner si nécessaire
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            
            grid[row*h:(row+1)*h, col*w:(col+1)*w] = img
        
        return grid
