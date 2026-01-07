"""
Composant d'upload de fichiers pour Streamlit
"""

import streamlit as st
from utils.helpers import detect_file_type, validate_upload
from pathlib import Path


def file_uploader_component():
    """
    Composant d'upload de fichiers avec validation
    
    Returns:
        (uploaded_file, file_type) ou (None, None)
    """
    st.subheader("📁 Charger un fichier")
    
    # Zone d'upload
    uploaded_file = st.file_uploader(
        "Glissez-déposez ou sélectionnez un fichier",
        type=['jpg', 'jpeg', 'png', 'bmp', 'wav', 'mp3', 'flac', 'ogg'],
        help="Formats supportés : Images (jpg, png) et Audio (wav, mp3)"
    )
    
    if uploaded_file is None:
        st.info("👆 Veuillez charger un fichier pour commencer")
        return None, None
    
    # Validation
    is_valid, message = validate_upload(uploaded_file)
    
    if not is_valid:
        st.error(f"❌ {message}")
        return None, None
    
    # Détecter le type
    file_type = detect_file_type(uploaded_file.name)
    
    # Afficher les informations
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Type", file_type.upper())
    
    with col2:
        file_size_mb = uploaded_file.size / (1024 * 1024)
        st.metric("Taille", f"{file_size_mb:.2f} MB")
    
    with col3:
        st.metric("Format", Path(uploaded_file.name).suffix.upper())
    
    st.success(f"✅ Fichier chargé : {uploaded_file.name}")
    
    return uploaded_file, file_type


def display_preview(file_obj, file_type):
    """
    Affiche un aperçu du fichier chargé
    
    Args:
        file_obj: Objet fichier uploadé
        file_type: 'image' ou 'audio'
    """
    st.subheader("🔍 Aperçu")
    
    if file_type == 'image':
        from PIL import Image
        image = Image.open(file_obj)
        
        # Créer miniature
        max_width = 400
        ratio = max_width / image.width
        new_height = int(image.height * ratio)
        image_resized = image.resize((max_width, new_height))
        
        st.image(image_resized, caption=f"Image : {file_obj.name}")
        
        # Informations
        st.info(f"Dimensions : {image.width} x {image.height} pixels")
    
    elif file_type == 'audio':
        st.audio(file_obj, format='audio/wav')
        st.info("🎵 Fichier audio chargé")
    
    # Réinitialiser le pointeur du fichier
    file_obj.seek(0)


def batch_uploader_component():
    """
    Composant pour uploader plusieurs fichiers
    
    Returns:
        Liste de (file, file_type)
    """
    st.subheader("📁 Charger plusieurs fichiers")
    
    uploaded_files = st.file_uploader(
        "Sélectionnez plusieurs fichiers",
        type=['jpg', 'jpeg', 'png', 'bmp', 'wav', 'mp3'],
        accept_multiple_files=True,
        help="Vous pouvez sélectionner plusieurs fichiers du même type"
    )
    
    if not uploaded_files:
        st.info("👆 Sélectionnez au moins un fichier")
        return []
    
    # Valider chaque fichier
    valid_files = []
    file_types = set()
    
    for file_obj in uploaded_files:
        is_valid, message = validate_upload(file_obj)
        
        if is_valid:
            file_type = detect_file_type(file_obj.name)
            file_types.add(file_type)
            valid_files.append((file_obj, file_type))
        else:
            st.warning(f"⚠️ {file_obj.name}: {message}")
    
    # Vérifier l'homogénéité
    if len(file_types) > 1:
        st.error("❌ Tous les fichiers doivent être du même type (images OU audio)")
        return []
    
    st.success(f"✅ {len(valid_files)} fichier(s) valide(s)")
    
    # Afficher la liste
    with st.expander("📋 Voir les fichiers chargés"):
        for idx, (file_obj, file_type) in enumerate(valid_files, 1):
            st.write(f"{idx}. {file_obj.name} ({file_type})")
    
    return valid_files


def download_button_component(file_path, file_name, button_text="📥 Télécharger"):
    """
    Crée un bouton de téléchargement
    
    Args:
        file_path: Chemin du fichier
        file_name: Nom du fichier pour le téléchargement
        button_text: Texte du bouton
    """
    try:
        with open(file_path, 'rb') as f:
            file_data = f.read()
        
        st.download_button(
            label=button_text,
            data=file_data,
            file_name=file_name,
            mime='application/octet-stream'
        )
    except Exception as e:
        st.error(f"Erreur lors de la préparation du téléchargement : {e}")
