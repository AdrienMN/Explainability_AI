"""
Page d'analyse simple - Inférence avec une méthode XAI
"""

import streamlit as st
import numpy as np
from PIL import Image
import sys
from pathlib import Path

# Ajouter le chemin parent
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.components.uploader import file_uploader_component, display_preview
from app.components.model_selector import model_selector_component, xai_method_selector, analysis_options_component
from app.components.visualizer import (
    display_prediction_results,
    display_xai_explanation,
    display_audio_analysis
)
from core.preprocessing import ImageProcessor, AudioProcessor
from core.models import get_registry
from core.explainability import GradientCAM, LIMEExplainer, SHAPExplainer
from utils.helpers import extract_ground_truth


def render():
    """Rendu de la page d'analyse simple"""
    
    st.title("🔬 Analyse Simple")
    st.markdown("Analysez un fichier avec un modèle et une méthode XAI")
    
    # Options dans la sidebar
    options = analysis_options_component()
    
    # Section 1: Upload du fichier
    uploaded_file, file_type = file_uploader_component()
    
    if uploaded_file is None:
        st.info("👆 Commencez par charger un fichier")
        return
    
    # Afficher aperçu
    display_preview(uploaded_file, file_type)
    
    st.markdown("---")
    
    # Section 2: Sélection du modèle
    model_key = model_selector_component(file_type)
    
    if model_key is None:
        return
    
    st.markdown("---")
    
    # Section 3: Sélection de la méthode XAI
    xai_method, xai_options = xai_method_selector(file_type, mode='single')
    
    st.markdown("---")
    
    # Bouton d'analyse
    if st.button("🚀 Lancer l'analyse", type="primary", use_container_width=True):
        with st.spinner("⏳ Analyse en cours..."):
            try:
                results = perform_analysis(
                    uploaded_file=uploaded_file,
                    file_type=file_type,
                    model_key=model_key,
                    xai_method=xai_method,
                    xai_options=xai_options,
                    options=options
                )
                
                if results:
                    display_results(results, uploaded_file.name, options)
                    st.success("✅ Analyse terminée avec succès !")
                
            except Exception as e:
                st.error(f"❌ Erreur lors de l'analyse : {str(e)}")
                st.exception(e)


def perform_analysis(
    uploaded_file,
    file_type: str,
    model_key: str,
    xai_method: str,
    xai_options: dict,
    options: dict
):
    """
    Effectue l'analyse complète
    
    Returns:
        Dictionnaire de résultats
    """
    # Charger le modèle
    registry = get_registry()
    model = registry.load_model(model_key, file_type, device=options['device'])
    
    # Prétraitement selon le type
    if file_type == 'image':
        return analyze_image(
            uploaded_file, model, model_key,
            xai_method, xai_options, options
        )
    else:  # audio
        return analyze_audio(
            uploaded_file, model, model_key,
            xai_method, xai_options, options
        )


def analyze_image(
    uploaded_file,
    model,
    model_key: str,
    xai_method: str,
    xai_options: dict,
    options: dict
):
    """Analyse d'une image"""
    
    # Prétraitement
    processor = ImageProcessor()
    image = processor.load_image(uploaded_file)
    image_array = processor.preprocess_for_visualization(image)
    input_tensor = processor.preprocess_for_model(image)
    
    # Prédiction
    pred_idx, confidence, all_probs = model.predict(input_tensor)
    
    # Récupérer les noms de classes
    from utils.config import MODEL_CONFIGS
    class_names = MODEL_CONFIGS['image'][model_key]['classes']
    predicted_class = class_names[pred_idx]
    
    # Vérité terrain
    ground_truth = None
    if options['show_ground_truth']:
        ground_truth = extract_ground_truth(uploaded_file.name, 'image')
    
    # Génération de l'explication XAI
    explanation_image, metadata = generate_xai_explanation(
        image_array, input_tensor, model,
        xai_method, xai_options, pred_idx
    )
    
    return {
        'original_image': image_array,
        'explanation_image': explanation_image,
        'predicted_class': predicted_class,
        'confidence': confidence,
        'all_probs': all_probs,
        'class_names': class_names,
        'ground_truth': ground_truth,
        'xai_method': xai_method,
        'metadata': metadata
    }


def analyze_audio(
    uploaded_file,
    model,
    model_key: str,
    xai_method: str,
    xai_options: dict,
    options: dict
):
    """Analyse d'un fichier audio"""
    
    # Prétraitement
    processor = AudioProcessor()
    input_tensor, spec_image = processor.preprocess_for_model(uploaded_file)
    
    # Prédiction
    pred_idx, confidence, all_probs = model.predict(input_tensor)
    
    # Noms de classes
    from utils.config import MODEL_CONFIGS
    class_names = MODEL_CONFIGS['audio'][model_key]['classes']
    predicted_class = class_names[pred_idx]
    
    # Vérité terrain
    ground_truth = None
    if options['show_ground_truth']:
        ground_truth = extract_ground_truth(uploaded_file.name, 'audio')
    
    # Génération de l'explication XAI
    explanation_image, metadata = generate_xai_explanation(
        spec_image, input_tensor, model,
        xai_method, xai_options, pred_idx
    )
    
    # Forme d'onde
    uploaded_file.seek(0)
    audio, _ = processor.load_audio(uploaded_file)
    waveform_img = processor.visualize_waveform(audio)
    
    return {
        'original_image': spec_image,
        'explanation_image': explanation_image,
        'predicted_class': predicted_class,
        'confidence': confidence,
        'all_probs': all_probs,
        'class_names': class_names,
        'ground_truth': ground_truth,
        'xai_method': xai_method,
        'metadata': metadata,
        'waveform': waveform_img,
        'spectrogram': spec_image
    }


def generate_xai_explanation(
    original_image: np.ndarray,
    input_tensor,
    model,
    xai_method: str,
    xai_options: dict,
    target_class: int
):
    """
    Génère une explication XAI
    
    Returns:
        (explanation_image, metadata)
    """
    if xai_method == 'gradcam':
        explainer = GradientCAM(model)
        heatmap, pred_class, conf = explainer.generate_cam(input_tensor, target_class)
        
        colormap = xai_options.get('colormap', 'jet')
        alpha = xai_options.get('alpha', 0.5)
        
        import cv2
        colormap_mapping = {
            'jet': cv2.COLORMAP_JET,
            'hot': cv2.COLORMAP_HOT,
            'viridis': cv2.COLORMAP_VIRIDIS,
            'plasma': cv2.COLORMAP_PLASMA
        }
        
        explanation = explainer.overlay_heatmap(
            original_image,
            heatmap,
            alpha=alpha,
            colormap=colormap_mapping.get(colormap, cv2.COLORMAP_JET)
        )
        
        metadata = {
            'method': 'Gradient-CAM',
            'target_class': pred_class,
            'confidence': conf
        }
    
    elif xai_method == 'lime':
        explainer = LIMEExplainer(
            model,
            num_samples=xai_options.get('num_samples', 1000),
            num_features=xai_options.get('num_features', 10)
        )
        
        explanation, metadata = explainer.explain(original_image)
        metadata['method'] = 'LIME'
    
    elif xai_method == 'shap':
        explainer = SHAPExplainer(
            model,
            num_background=xai_options.get('num_background', 50)
        )
        
        heatmap, metadata = explainer.explain(original_image, target_class)
        explanation = explainer.visualize_shap(original_image, heatmap)
        metadata['method'] = 'SHAP'
    
    else:
        raise ValueError(f"Méthode XAI inconnue: {xai_method}")
    
    return explanation, metadata


def display_results(results: dict, filename: str, options: dict):
    """Affiche les résultats de l'analyse"""
    
    st.markdown("---")
    st.markdown("## 📊 Résultats")
    
    # Résultats de prédiction
    display_prediction_results(
        predicted_class=results['predicted_class'],
        confidence=results['confidence'],
        all_probs=results['all_probs'],
        class_names=results['class_names'],
        ground_truth=results.get('ground_truth')
    )
    
    st.markdown("---")
    
    # Analyse audio spécifique
    if 'waveform' in results:
        display_audio_analysis(
            spectrogram=results['spectrogram'],
            waveform_image=results['waveform']
        )
        st.markdown("---")
    
    # Explication XAI
    display_xai_explanation(
        original_image=results['original_image'],
        explanation_image=results['explanation_image'],
        method_name=results['xai_method'].upper(),
        metadata=results['metadata']
    )
