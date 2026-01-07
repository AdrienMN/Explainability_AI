"""
Module de traitement audio : conversion en spectrogrammes pour les modèles CNN
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional
import torch
from PIL import Image
import matplotlib.pyplot as plt
import io


class AudioProcessor:
    """Classe pour le traitement de fichiers audio"""
    
    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        duration: float = 3.0,
        target_size: Tuple[int, int] = (224, 224)
    ):
        """
        Initialise le processeur audio
        
        Args:
            sample_rate: Taux d'échantillonnage
            n_mels: Nombre de bandes mel
            n_fft: Taille de la FFT
            hop_length: Longueur du saut
            duration: Durée à extraire en secondes
            target_size: Dimensions du spectrogramme final
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration = duration
        self.target_size = target_size
        self.max_samples = int(sample_rate * duration)
    
    def load_audio(self, file_obj) -> Tuple[np.ndarray, int]:
        """
        Charge un fichier audio
        
        Args:
            file_obj: Objet fichier ou chemin
            
        Returns:
            (audio_data, sample_rate)
        """
        if isinstance(file_obj, str):
            audio, sr = librosa.load(file_obj, sr=self.sample_rate)
        else:
            # Pour un objet fichier uploadé
            audio, sr = sf.read(file_obj)
            if sr != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
        
        return audio, self.sample_rate
    
    def extract_segment(self, audio: np.ndarray) -> np.ndarray:
        """
        Extrait un segment de durée fixe
        
        Args:
            audio: Données audio
            
        Returns:
            Segment audio
        """
        if len(audio) > self.max_samples:
            # Prendre du milieu
            start = (len(audio) - self.max_samples) // 2
            return audio[start:start + self.max_samples]
        else:
            # Padding si trop court
            padding = self.max_samples - len(audio)
            return np.pad(audio, (0, padding), mode='constant')
    
    def compute_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Calcule le spectrogramme Mel
        
        Args:
            audio: Données audio
            
        Returns:
            Spectrogramme Mel (dB)
        """
        # Calculer spectrogramme mel
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Convertir en échelle dB
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def spectrogram_to_image(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Convertit un spectrogramme en image RGB
        
        Args:
            mel_spec: Spectrogramme Mel
            
        Returns:
            Image RGB (H, W, 3)
        """
        # Normaliser entre 0 et 1
        mel_norm = (mel_spec - mel_spec.min()) / (mel_spec.max() - mel_spec.min())
        
        # Appliquer colormap
        cmap = plt.cm.viridis
        colored = cmap(mel_norm)
        
        # Convertir en RGB uint8
        rgb = (colored[:, :, :3] * 255).astype(np.uint8)
        
        # Redimensionner à la taille cible
        pil_img = Image.fromarray(rgb)
        pil_img = pil_img.resize(self.target_size, Image.Resampling.BILINEAR)
        
        return np.array(pil_img)
    
    def preprocess_for_model(self, file_obj) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Pipeline complet : audio -> spectrogramme -> tensor
        
        Args:
            file_obj: Fichier audio
            
        Returns:
            (tensor_pytorch, image_rgb)
        """
        # Charger audio
        audio, _ = self.load_audio(file_obj)
        
        # Extraire segment
        audio_segment = self.extract_segment(audio)
        
        # Calculer spectrogramme
        mel_spec = self.compute_mel_spectrogram(audio_segment)
        
        # Convertir en image RGB
        spec_image = self.spectrogram_to_image(mel_spec)
        
        # Convertir en tensor PyTorch
        # Normaliser avec ImageNet stats
        tensor = torch.from_numpy(spec_image).float() / 255.0
        tensor = tensor.permute(2, 0, 1)  # HWC -> CHW
        
        # Normalisation ImageNet
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        
        # Ajouter dimension batch
        tensor = tensor.unsqueeze(0)
        
        return tensor, spec_image
    
    def compute_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """
        Calcule les coefficients MFCC
        
        Args:
            audio: Données audio
            n_mfcc: Nombre de coefficients
            
        Returns:
            Matrice MFCC
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return mfcc
    
    def visualize_waveform(self, audio: np.ndarray) -> Image.Image:
        """
        Crée une visualisation de la forme d'onde
        
        Args:
            audio: Données audio
            
        Returns:
            Image PIL de la forme d'onde
        """
        fig, ax = plt.subplots(figsize=(10, 3))
        
        times = np.arange(len(audio)) / self.sample_rate
        ax.plot(times, audio, linewidth=0.5)
        ax.set_xlabel('Temps (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title('Forme d\'onde')
        ax.grid(True, alpha=0.3)
        
        # Convertir en image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        plt.close(fig)
        
        return img
    
    def extract_features(self, audio: np.ndarray) -> dict:
        """
        Extrait diverses caractéristiques audio
        
        Args:
            audio: Données audio
            
        Returns:
            Dictionnaire de features
        """
        features = {}
        
        # Énergie RMS
        features['rms'] = librosa.feature.rms(y=audio)[0]
        
        # Zero-crossing rate
        features['zcr'] = librosa.feature.zero_crossing_rate(audio)[0]
        
        # Centroïde spectral
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate
        )[0]
        
        # Rolloff spectral
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate
        )[0]
        
        return features
    
    def augment_audio(
        self,
        audio: np.ndarray,
        noise_factor: float = 0.005,
        pitch_shift: int = 0
    ) -> np.ndarray:
        """
        Applique des augmentations sur l'audio
        
        Args:
            audio: Données audio
            noise_factor: Facteur de bruit
            pitch_shift: Décalage de pitch (demi-tons)
            
        Returns:
            Audio augmenté
        """
        augmented = audio.copy()
        
        # Ajout de bruit
        if noise_factor > 0:
            noise = np.random.randn(len(audio))
            augmented = augmented + noise_factor * noise
        
        # Pitch shifting
        if pitch_shift != 0:
            augmented = librosa.effects.pitch_shift(
                augmented,
                sr=self.sample_rate,
                n_steps=pitch_shift
            )
        
        return augmented
