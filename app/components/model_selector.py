"""
Composant de sélection de modèles pour Streamlit
"""

import streamlit as st
from core.models import get_registry
from utils.helpers import list_compatible_models, get_model_info


def model_selector_component(file_type):
    """
    Composant de sélection de modèle
    
    Args:
        file_type: 'image' ou 'audio'
        
    Returns:
        model_key sélectionné ou None
    """
    st.subheader("🤖 Sélectionner un modèle")
    
    # Récupérer les modèles compatibles
    compatible_models = list_compatible_models(file_type)
    
    if not compatible_models:
        st.error(f"❌ Aucun modèle disponible pour {file_type}")
        return None
    
    # Créer les options avec noms conviviaux
    model_options = {}
    for model_key in compatible_models:
        model_info = get_model_info(model_key, file_type)
        display_name = model_info.get('name', model_key.upper())
        model_options[display_name] = model_key
    
    # Sélection
    selected_display = st.selectbox(
        f"Modèle de classification {file_type}",
        options=list(model_options.keys()),
        help=f"Choisissez un modèle pré-entraîné pour {file_type}"
    )
    
    selected_key = model_options[selected_display]
    
    # Afficher les détails du modèle
    with st.expander("ℹ️ Détails du modèle"):
        model_info = get_model_info(selected_key, file_type)
        
        st.write(f"**Architecture** : {model_info.get('name', 'N/A')}")
        st.write(f"**Taille d'entrée** : {model_info.get('input_size', 'N/A')}")
        st.write(f"**Classes** : {', '.join(model_info.get('classes', []))}")
        
        # Informations spécifiques
        if file_type == 'image':
            st.info("Ce modèle classifie les images médicales")
        elif file_type == 'audio':
            st.info("Ce modèle détecte l'authenticité des fichiers audio")
    
    return selected_key


def xai_method_selector(file_type, mode='single'):
    """
    Sélecteur de méthode(s) XAI
    
    Args:
        file_type: 'image' ou 'audio'
        mode: 'single' ou 'multiple'
        
    Returns:
        Méthode(s) sélectionnée(s)
    """
    st.subheader("🔬 Méthode d'explicabilité")
    
    xai_methods = {
        'Gradient-CAM': 'gradcam',
        'LIME': 'lime',
        'SHAP': 'shap'
    }
    
    if mode == 'single':
        selected_display = st.selectbox(
            "Choisir une méthode XAI",
            options=list(xai_methods.keys()),
            help="Sélectionnez la méthode d'explicabilité à appliquer"
        )
        
        selected_method = xai_methods[selected_display]
        
        # Descriptions
        descriptions = {
            'gradcam': "Visualise les régions importantes via les gradients des couches convolutionnelles",
            'lime': "Explique localement en perturbant l'entrée avec des superpixels",
            'shap': "Calcule les valeurs de Shapley pour une attribution équitable des features"
        }
        
        st.info(descriptions[selected_method])
        
        # Options avancées
        with st.expander("⚙️ Options avancées"):
            options = {}
            
            if selected_method == 'gradcam':
                options['colormap'] = st.selectbox(
                    "Colormap",
                    ['jet', 'hot', 'viridis', 'plasma'],
                    index=0
                )
                options['alpha'] = st.slider(
                    "Transparence de l'overlay",
                    0.0, 1.0, 0.5, 0.1
                )
            
            elif selected_method == 'lime':
                options['num_samples'] = st.slider(
                    "Nombre d'échantillons",
                    100, 2000, 1000, 100
                )
                options['num_features'] = st.slider(
                    "Nombre de features à afficher",
                    5, 20, 10, 1
                )
            
            elif selected_method == 'shap':
                options['num_background'] = st.slider(
                    "Échantillons de fond",
                    10, 100, 50, 10
                )
                st.warning("⚠️ SHAP peut prendre plusieurs secondes à calculer")
        
        return selected_method, options
    
    else:  # mode multiple
        st.info("📊 Toutes les méthodes XAI seront appliquées pour comparaison")
        return list(xai_methods.values()), {}


def model_comparison_selector(file_type):
    """
    Sélecteur pour comparer plusieurs modèles
    
    Args:
        file_type: 'image' ou 'audio'
        
    Returns:
        Liste de model_keys sélectionnés
    """
    st.subheader("🤖 Sélectionner les modèles à comparer")
    
    compatible_models = list_compatible_models(file_type)
    
    if not compatible_models:
        st.error(f"❌ Aucun modèle disponible pour {file_type}")
        return []
    
    # Options avec noms
    model_options = {}
    for model_key in compatible_models:
        model_info = get_model_info(model_key, file_type)
        display_name = model_info.get('name', model_key.upper())
        model_options[display_name] = model_key
    
    # Multi-sélection
    selected_displays = st.multiselect(
        f"Modèles {file_type} à comparer",
        options=list(model_options.keys()),
        default=list(model_options.keys())[:2] if len(model_options) >= 2 else list(model_options.keys()),
        help="Sélectionnez au moins 2 modèles pour la comparaison"
    )
    
    selected_keys = [model_options[name] for name in selected_displays]
    
    if len(selected_keys) < 2:
        st.warning("⚠️ Veuillez sélectionner au moins 2 modèles pour la comparaison")
    
    return selected_keys


def analysis_options_component():
    """
    Options générales d'analyse
    
    Returns:
        Dictionnaire d'options
    """
    with st.sidebar:
        st.header("⚙️ Paramètres d'analyse")
        
        options = {}
        
        # Device
        options['device'] = st.selectbox(
            "Device de calcul",
            ['cpu', 'cuda'],
            index=0,
            help="Utilisez 'cuda' si vous avez un GPU NVIDIA"
        )
        
        # Affichage
        options['show_confidence'] = st.checkbox(
            "Afficher les scores de confiance",
            value=True
        )
        
        options['show_ground_truth'] = st.checkbox(
            "Extraire la vérité terrain du nom de fichier",
            value=True,
            help="Tente d'identifier la vraie classe depuis le nom du fichier"
        )
        
        # Visualisation
        options['overlay_alpha'] = st.slider(
            "Transparence des overlays",
            0.0, 1.0, 0.5, 0.05
        )

        return options
