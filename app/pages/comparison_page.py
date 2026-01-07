"""
Page de comparaison des méthodes XAI
"""

import streamlit as st
import numpy as np
from PIL import Image
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.components.uploader import file_uploader_component, display_preview
from app.components.model_selector import model_selector_component, analysis_options_component
from app.components.visualizer import (
    display_prediction_results,
    display_comparison_grid,
    display_audio_analysis
)
from core.preprocessing import ImageProcessor, AudioProcessor
from core.models import get_registry
from core.explainability import GradientCAM, LIMEExplainer, SHAPExplainer
from utils.helpers import extract_ground_truth


def render():
    """Rendu de la page de comparaison"""
    
    st.title("📊 Comparaison des Méthodes XAI")
    st.markdown("Comparez Grad-CAM, LIME et SHAP côte à côte")
    
    # Options
    options = analysis_options_component()
    
    # Upload
    uploaded_file, file_type = file_uploader_component()
    
    if uploaded_file is None:
        st.info("👆 Commencez par charger un fichier")
        return
    
    display_preview(uploaded_file, file_type)
    st.markdown("---")
    
    # Sélection du modèle
    model_key = model_selector_component(file_type)
    
    if model_key is None:
        return
    
    st.markdown("---")
    
    # Informations sur la comparaison
    st.info("""
    ℹ️ **Mode de comparaison** : Toutes les méthodes XAI (Grad-CAM, LIME, SHAP) 
    seront appliquées automatiquement pour vous permettre de comparer leurs résultats.
    
    ⚠️ **Note** : Cette analyse peut prendre quelques secondes, surtout pour SHAP.
    """)
    
    # Bouton de lancement
    if st.button("🚀 Comparer les méthodes XAI", type="primary", use_container_width=True):
        with st.spinner("⏳ Génération des explications..."):
            try:
                results = perform_comparison(
                    uploaded_file=uploaded_file,
                    file_type=file_type,
                    model_key=model_key,
                    options=options
                )
                
                if results:
                    display_comparison_results(results, uploaded_file.name, options)
                    st.success("✅ Comparaison terminée !")
                
            except Exception as e:
                st.error(f"❌ Erreur lors de la comparaison : {str(e)}")
                st.exception(e)


def perform_comparison(
    uploaded_file,
    file_type: str,
    model_key: str,
    options: dict
):
    """
    Effectue la comparaison des 3 méthodes XAI
    
    Returns:
        Dictionnaire de résultats
    """
    # Charger le modèle
    registry = get_registry()
    model = registry.load_model(model_key, file_type, device=options['device'])
    
    # Prétraitement
    if file_type == 'image':
        processor = ImageProcessor()
        image = processor.load_image(uploaded_file)
        image_array = processor.preprocess_for_visualization(image)
        input_tensor = processor.preprocess_for_model(image)
    else:  # audio
        processor = AudioProcessor()
        input_tensor, image_array = processor.preprocess_for_model(uploaded_file)
    
    # Prédiction
    pred_idx, confidence, all_probs = model.predict(input_tensor)
    
    # Noms de classes
    from utils.config import MODEL_CONFIGS
    class_names = MODEL_CONFIGS[file_type][model_key]['classes']
    predicted_class = class_names[pred_idx]
    
    # Vérité terrain
    ground_truth = None
    if options['show_ground_truth']:
        ground_truth = extract_ground_truth(uploaded_file.name, file_type)
    
    # Générer les 3 explications
    explanations = {}
    
    # 1. Grad-CAM
    with st.spinner("Génération de Grad-CAM..."):
        gradcam_explainer = GradientCAM(model)
        heatmap, _, _ = gradcam_explainer.generate_cam(input_tensor, pred_idx)
        explanations['Grad-CAM'] = gradcam_explainer.overlay_heatmap(
            image_array, heatmap, alpha=options.get('overlay_alpha', 0.5)
        )
    
    # 2. LIME
    with st.spinner("Génération de LIME (peut prendre un moment)..."):
        lime_explainer = LIMEExplainer(model, num_samples=500, num_features=10)
        lime_image, _ = lime_explainer.explain(image_array, positive_only=True)
        explanations['LIME'] = lime_image
    
    # 3. SHAP
    with st.spinner("Génération de SHAP (peut être lent)..."):
        shap_explainer = SHAPExplainer(model, num_background=30)
        shap_heatmap, _ = shap_explainer.explain(image_array, pred_idx)
        explanations['SHAP'] = shap_explainer.visualize_shap(
            image_array, shap_heatmap, alpha=options.get('overlay_alpha', 0.5)
        )
    
    # Informations audio supplémentaires
    extra_info = {}
    if file_type == 'audio':
        uploaded_file.seek(0)
        audio, _ = processor.load_audio(uploaded_file)
        extra_info['waveform'] = processor.visualize_waveform(audio)
        extra_info['spectrogram'] = image_array
    
    return {
        'original_image': image_array,
        'explanations': explanations,
        'predicted_class': predicted_class,
        'confidence': confidence,
        'all_probs': all_probs,
        'class_names': class_names,
        'ground_truth': ground_truth,
        **extra_info
    }


def display_comparison_results(results: dict, filename: str, options: dict):
    """Affiche les résultats de la comparaison"""
    
    st.markdown("---")
    st.markdown("## 📊 Résultats de la Comparaison")
    
    # Résultats de prédiction
    display_prediction_results(
        predicted_class=results['predicted_class'],
        confidence=results['confidence'],
        all_probs=results['all_probs'],
        class_names=results['class_names'],
        ground_truth=results.get('ground_truth')
    )
    
    st.markdown("---")
    
    # Audio spécifique
    if 'waveform' in results:
        display_audio_analysis(
            spectrogram=results['spectrogram'],
            waveform_image=results['waveform']
        )
        st.markdown("---")
    
    # Grille de comparaison
    display_comparison_grid(
        original_image=results['original_image'],
        explanations=results['explanations'],
        class_names=results['class_names']
    )
    
    st.markdown("---")
    
    # Analyse détaillée
    st.markdown("## 🔍 Analyse Détaillée")
    
    # Tabs pour chaque méthode
    tab1, tab2, tab3 = st.tabs(["📈 Grad-CAM", "🔬 LIME", "🎯 SHAP"])
    
    with tab1:
        st.markdown("### Gradient-CAM")
        st.image(results['explanations']['Grad-CAM'], use_container_width=True)
        st.markdown("""
        **Principe** : Utilise les gradients de la dernière couche convolutionnelle 
        pour identifier les régions qui contribuent le plus à la prédiction.
        
        **Avantages** :
        - ⚡ Très rapide
        - 🎯 Précis sur les réseaux convolutionnels
        - 👁️ Visualisation intuitive
        
        **Limitations** :
        - Spécifique aux CNN
        - Ne capture que les features spatiales
        """)
    
    with tab2:
        st.markdown("### LIME")
        st.image(results['explanations']['LIME'], use_container_width=True)
        st.markdown("""
        **Principe** : Crée un modèle linéaire local en perturbant l'entrée 
        avec des superpixels pour expliquer la prédiction.
        
        **Avantages** :
        - 🔄 Agnostique au modèle
        - 🧩 Segmentation visuelle claire
        - 📊 Interprétation locale fidèle
        
        **Limitations** :
        - ⏱️ Plus lent que Grad-CAM
        - Sensible aux paramètres de segmentation
        """)
    
    with tab3:
        st.markdown("### SHAP")
        st.image(results['explanations']['SHAP'], use_container_width=True)
        st.markdown("""
        **Principe** : Utilise la théorie des jeux (valeurs de Shapley) 
        pour attribuer équitablement l'importance à chaque feature.
        
        **Avantages** :
        - 🎓 Fondement théorique solide
        - ⚖️ Attribution équitable
        - 🔍 Très précis
        
        **Limitations** :
        - 🐌 Lent sur de grandes images
        - 💻 Gourmand en ressources
        """)
    
    # Recommandations
    st.markdown("---")
    st.markdown("## 💡 Recommandations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **Utilisez Grad-CAM si** :
        - Vous voulez une analyse rapide
        - Vous travaillez avec des CNN
        - Vous voulez comprendre "où" le modèle regarde
        """)
    
    with col2:
        st.info("""
        **Utilisez LIME ou SHAP si** :
        - Vous voulez une explication plus détaillée
        - Vous avez besoin d'une justification rigoureuse
        - Le temps de calcul n'est pas critique
        """)


def create_comparison_report(results: dict, filename: str):
    """
    Crée un rapport de comparaison
    
    Returns:
        Texte du rapport
    """
    report = f"""
# Rapport de Comparaison XAI

## Fichier analysé
- **Nom** : {filename}
- **Prédiction** : {results['predicted_class'].upper()}
- **Confiance** : {results['confidence']:.2%}
- **Vérité terrain** : {results.get('ground_truth', 'N/A')}

## Méthodes comparées
1. **Grad-CAM** : Visualisation rapide via gradients
2. **LIME** : Approximation locale par superpixels
3. **SHAP** : Attribution basée sur les valeurs de Shapley

## Observations
Les trois méthodes ont été appliquées sur la même prédiction.
Chaque méthode met en évidence différents aspects de la décision du modèle.

## Conclusion
Pour une analyse complète, il est recommandé de considérer les résultats 
des trois méthodes de manière complémentaire plutôt qu'exclusive.
    """
    
    return report
