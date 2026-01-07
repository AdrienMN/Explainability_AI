"""
Application principale Streamlit pour l'analyse XAI multimodale
"""

import streamlit as st
import sys
from pathlib import Path

# Ajouter le répertoire parent au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import STREAMLIT_CONFIG


def main():
    """Point d'entrée principal de l'application"""
    
    # Configuration de la page
    st.set_page_config(
        page_title=STREAMLIT_CONFIG['page_title'],
        page_icon=STREAMLIT_CONFIG['page_icon'],
        layout=STREAMLIT_CONFIG['layout'],
        initial_sidebar_state=STREAMLIT_CONFIG['initial_sidebar_state']
    )
    
    # Titre principal
    st.title("🔍 Plateforme XAI Multimodale")
    st.markdown("### Intelligence Artificielle Explicable pour Images et Audio")
    
    # Description
    st.markdown("""
    Cette plateforme unifiée permet d'analyser et d'expliquer les prédictions de modèles 
    d'intelligence artificielle pour deux modalités :
    
    - **🖼️ Images** : Classification d'images médicales
    - **🎵 Audio** : Détection d'authenticité de fichiers audio
    
    ---
    """)
    
    # Navigation dans la sidebar
    st.sidebar.title("🧭 Navigation")
    st.sidebar.markdown("Sélectionnez un mode d'analyse :")
    
    page = st.sidebar.radio(
        "Mode",
        ["🏠 Accueil", "🔬 Analyse Simple", "📊 Comparaison XAI", "⚙️ À propos"],
        label_visibility="collapsed"
    )
    
    # Router vers la page appropriée
    if page == "🏠 Accueil":
        show_home_page()
    elif page == "🔬 Analyse Simple":
        show_inference_page()
    elif page == "📊 Comparaison XAI":
        show_comparison_page()
    elif page == "⚙️ À propos":
        show_about_page()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📚 Ressources")
    st.sidebar.markdown("""
    - [Documentation](https://github.com)
    - [Report a Bug](https://github.com/issues)
    - [Give Feedback](https://forms.gle/)
    """)


def show_home_page():
    """Page d'accueil"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("## 🔬 Analyse Simple")
        st.markdown("""
        Mode d'analyse rapide :
        - Chargez un fichier (image ou audio)
        - Sélectionnez un modèle
        - Choisissez une méthode XAI
        - Visualisez l'explication
        """)
        if st.button("Lancer l'analyse simple", use_container_width=True):
            st.session_state.page = "🔬 Analyse Simple"
            st.rerun()
    
    with col2:
        st.markdown("## 📊 Comparaison XAI")
        st.markdown("""
        Mode de comparaison avancé :
        - Chargez un fichier
        - Sélectionnez un modèle
        - Comparez automatiquement les 3 méthodes XAI
        - Analysez les différences
        """)
        if st.button("Lancer la comparaison", use_container_width=True):
            st.session_state.page = "📊 Comparaison XAI"
            st.rerun()
    
    # Fonctionnalités
    st.markdown("---")
    st.markdown("## ✨ Fonctionnalités")
    
    features_col1, features_col2, features_col3 = st.columns(3)
    
    with features_col1:
        st.markdown("### 🎯 Précis")
        st.markdown("Modèles pré-entraînés sur des datasets spécialisés")
    
    with features_col2:
        st.markdown("### ⚡ Rapide")
        st.markdown("Analyse en temps réel avec interface intuitive")
    
    with features_col3:
        st.markdown("### 🔍 Explicable")
        st.markdown("3 méthodes XAI complémentaires (Grad-CAM, LIME, SHAP)")
    
    # Méthodes XAI
    st.markdown("---")
    st.markdown("## 🧪 Méthodes d'explicabilité")
    
    xai_col1, xai_col2, xai_col3 = st.columns(3)
    
    with xai_col1:
        st.markdown("### Gradient-CAM")
        st.info("""
        Visualise les régions importantes via les gradients.
        - ✅ Rapide
        - ✅ Intuitif
        - ⚡ Temps réel
        """)
    
    with xai_col2:
        st.markdown("### LIME")
        st.info("""
        Approximation locale interprétable.
        - ✅ Agnostique au modèle
        - ✅ Segments visuels
        - ⏱️ Modéré
        """)
    
    with xai_col3:
        st.markdown("### SHAP")
        st.info("""
        Valeurs de Shapley théoriques.
        - ✅ Mathématiquement fondé
        - ✅ Précis
        - ⏱️ Plus lent
        """)


def show_inference_page():
    """Page d'analyse simple"""
    from app.pages import inference_page
    inference_page.render()


def show_comparison_page():
    """Page de comparaison XAI"""
    from app.pages import comparison_page
    comparison_page.render()


def show_about_page():
    """Page À propos"""
    st.markdown("## ℹ️ À propos")
    
    st.markdown("""
    ### Plateforme XAI Multimodale
    
    Cette plateforme a été développée dans le cadre d'un projet académique visant à 
    démocratiser l'accès aux techniques d'intelligence artificielle explicable.
    
    #### 🎯 Objectifs
    - Rendre les modèles d'IA plus transparents
    - Faciliter la compréhension des prédictions
    - Comparer différentes approches d'explicabilité
    
    #### 🛠️ Technologies utilisées
    - **Framework** : Streamlit
    - **Deep Learning** : PyTorch, TorchVision
    - **XAI** : Grad-CAM, LIME, SHAP
    - **Audio** : Librosa, SoundFile
    - **Visualisation** : Matplotlib, Seaborn, Plotly
    
    #### 📊 Modèles supportés
    
    **Images** :
    - AlexNet : Architecture classique CNN
    - DenseNet121 : Réseau dense moderne
    
    **Audio** :
    - MobileNetV2 : Architecture légère
    - VGG16 : Architecture profonde éprouvée
    
    #### 🔬 Méthodes XAI
    
    1. **Gradient-CAM** : Utilise les gradients des couches convolutionnelles pour 
       identifier les régions importantes de l'image.
       
    2. **LIME** : Crée un modèle linéaire local pour expliquer les prédictions 
       en perturbant l'entrée.
       
    3. **SHAP** : Calcule les valeurs de Shapley pour une attribution équitable 
       de l'importance de chaque feature.
    
    #### ⚠️ Limitations
    - Les modèles sont pré-entraînés et peuvent ne pas être optimaux pour tous les cas
    - SHAP peut être lent sur des images de grande taille
    - Les explications XAI sont des approximations et doivent être interprétées avec précaution
    
    #### 🙏 Remerciements
    Projet développé dans le cadre du cursus ESILV.

    ### Auteurs
    Alaric de Bastard
                
    Adrien de Mailly Nesle
    
    ---
    
    *Version 1.0.0 - Janvier 2026*
    """)
    
    # Contact
    with st.expander("📧 Contact"):
        st.markdown("""
        Pour toute question ou suggestion :
        - Email : [adrien.demaillynesle@gmail.com](mailto:adrien.demaillynesle@gmail.com)
        - GitHub : [github.com/alaricourge](https://github.com/alaricourge/explanability-main)
        """)


if __name__ == "__main__":
    main()
