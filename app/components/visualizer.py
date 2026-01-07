"""
Composant de visualisation des résultats XAI
"""

import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from utils.helpers import format_confidence, compute_confusion_metrics


def display_prediction_results(
    predicted_class: str,
    confidence: float,
    all_probs: np.ndarray,
    class_names: list,
    ground_truth: str = None
):
    """
    Affiche les résultats de prédiction
    
    Args:
        predicted_class: Classe prédite
        confidence: Score de confiance
        all_probs: Toutes les probabilités
        class_names: Noms des classes
        ground_truth: Vérité terrain (optionnel)
    """
    st.subheader("📊 Résultats de la prédiction")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Classe prédite",
            predicted_class.upper(),
            help="Classe avec la plus haute probabilité"
        )
    
    with col2:
        confidence_pct = format_confidence(confidence)
        st.metric(
            "Confiance",
            confidence_pct,
            help="Probabilité de la classe prédite"
        )
    
    with col3:
        if ground_truth:
            metrics = compute_confusion_metrics(predicted_class, ground_truth)
            status = metrics['status']
            
            status_colors = {
                'TP': '🟢',
                'TN': '🟢',
                'FP': '🔴',
                'FN': '🔴',
                'unknown': '⚪'
            }
            
            st.metric(
                "Statut",
                f"{status_colors.get(status, '⚪')} {status}",
                help=f"Vérité terrain : {ground_truth}"
            )
        else:
            st.metric("Vérité terrain", "Non disponible")
    
    # Graphique des probabilités
    st.markdown("#### Distribution des probabilités")
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    colors = ['#2ecc71' if i == class_names.index(predicted_class) else '#95a5a6' 
              for i in range(len(class_names))]
    
    bars = ax.barh(class_names, all_probs, color=colors)
    ax.set_xlabel('Probabilité')
    ax.set_xlim(0, 1)
    ax.grid(axis='x', alpha=0.3)
    
    # Ajouter les valeurs
    for i, (bar, prob) in enumerate(zip(bars, all_probs)):
        ax.text(
            prob + 0.02,
            i,
            f'{prob:.3f}',
            va='center',
            fontsize=10
        )
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def display_xai_explanation(
    original_image: np.ndarray,
    explanation_image: np.ndarray,
    method_name: str,
    metadata: dict = None
):
    """
    Affiche une explication XAI
    
    Args:
        original_image: Image originale
        explanation_image: Image avec explication
        method_name: Nom de la méthode
        metadata: Métadonnées supplémentaires
    """
    st.subheader(f"🔍 Explication : {method_name}")
    
    # Afficher côte à côte
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Image originale**")
        st.image(original_image, use_container_width=True)
    
    with col2:
        st.markdown(f"**{method_name} Overlay**")
        st.image(explanation_image, use_container_width=True)
    
    # Métadonnées
    if metadata:
        with st.expander("ℹ️ Détails de l'explication"):
            for key, value in metadata.items():
                if isinstance(value, (int, float, str)):
                    st.write(f"**{key}** : {value}")


def display_comparison_grid(
    original_image: np.ndarray,
    explanations: dict,
    class_names: list
):
    """
    Affiche une grille de comparaison des méthodes XAI
    
    Args:
        original_image: Image originale
        explanations: Dict {method_name: explanation_image}
        class_names: Noms des classes
    """
    st.subheader("📊 Comparaison des méthodes XAI")
    
    # Créer une grille
    num_methods = len(explanations)
    cols = st.columns(num_methods + 1)
    
    # Original
    with cols[0]:
        st.markdown("**Original**")
        st.image(original_image, use_container_width=True)
    
    # Explications
    for idx, (method_name, explanation) in enumerate(explanations.items(), 1):
        with cols[idx]:
            st.markdown(f"**{method_name}**")
            st.image(explanation, use_container_width=True)
    
    # Analyse comparative
    st.markdown("---")
    st.markdown("### 💡 Analyse comparative")
    
    comparison_text = """
    **Gradient-CAM** : Met en évidence les régions qui activent fortement les neurones.
    Rapide et efficace pour comprendre où le modèle "regarde".
    
    **LIME** : Explique localement en créant un modèle linéaire approximatif.
    Identifie les superpixels les plus importants pour la décision.
    
    **SHAP** : Utilise la théorie des jeux pour une attribution équitable.
    Plus précis mais plus coûteux en calcul.
    """
    
    st.info(comparison_text)


def display_audio_analysis(
    spectrogram: np.ndarray,
    waveform_image: Image.Image = None
):
    """
    Affiche l'analyse d'un fichier audio
    
    Args:
        spectrogram: Spectrogramme Mel
        waveform_image: Image de la forme d'onde (optionnel)
    """
    st.subheader("🎵 Analyse audio")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Spectrogramme Mel**")
        st.image(spectrogram, use_container_width=True)
        st.caption("Représentation temps-fréquence de l'audio")
    
    with col2:
        if waveform_image:
            st.markdown("**Forme d'onde**")
            st.image(waveform_image, use_container_width=True)
            st.caption("Amplitude du signal dans le temps")
        else:
            st.info("Forme d'onde non disponible")


def display_batch_results(results: list):
    """
    Affiche les résultats pour plusieurs fichiers
    
    Args:
        results: Liste de dictionnaires de résultats
    """
    st.subheader("📋 Résultats du batch")
    
    # Tableau récapitulatif
    import pandas as pd
    
    data = []
    for result in results:
        data.append({
            'Fichier': result['filename'],
            'Prédiction': result['prediction'],
            'Confiance': format_confidence(result['confidence']),
            'Statut': result.get('status', 'N/A')
        })
    
    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True)
    
    # Statistiques
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total", len(results))
    
    with col2:
        correct = sum(1 for r in results if r.get('status') in ['TP', 'TN'])
        st.metric("Corrects", correct)
    
    with col3:
        if len(results) > 0:
            accuracy = correct / len(results) * 100
            st.metric("Précision", f"{accuracy:.1f}%")


def display_model_comparison(
    predictions: dict,
    original_image: np.ndarray
):
    """
    Compare les prédictions de plusieurs modèles
    
    Args:
        predictions: Dict {model_name: (pred, conf, probs)}
        original_image: Image originale
    """
    st.subheader("🤖 Comparaison des modèles")
    
    # Afficher l'image
    col_img, col_stats = st.columns([1, 2])
    
    with col_img:
        st.image(original_image, caption="Image analysée", use_container_width=True)
    
    with col_stats:
        # Tableau de comparaison
        import pandas as pd
        
        data = []
        for model_name, (pred, conf, probs) in predictions.items():
            data.append({
                'Modèle': model_name,
                'Prédiction': pred,
                'Confiance': format_confidence(conf)
            })
        
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True)
        
        # Vérifier consensus
        preds = [p[0] for p in predictions.values()]
        if len(set(preds)) == 1:
            st.success("✅ Tous les modèles sont d'accord !")
        else:
            st.warning("⚠️ Les modèles ont des prédictions différentes")


def create_summary_report(
    filename: str,
    file_type: str,
    model_name: str,
    prediction: str,
    confidence: float,
    xai_methods: list,
    ground_truth: str = None
):
    """
    Crée un rapport récapitulatif
    
    Args:
        filename: Nom du fichier
        file_type: Type de fichier
        model_name: Nom du modèle
        prediction: Prédiction
        confidence: Confiance
        xai_methods: Méthodes XAI utilisées
        ground_truth: Vérité terrain
    
    Returns:
        Texte du rapport
    """
    report = f"""
# Rapport d'analyse XAI

## Informations générales
- **Fichier** : {filename}
- **Type** : {file_type.upper()}
- **Modèle** : {model_name}
- **Date** : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Résultats de classification
- **Prédiction** : {prediction.upper()}
- **Confiance** : {format_confidence(confidence)}
- **Vérité terrain** : {ground_truth if ground_truth else 'Non disponible'}

## Méthodes XAI appliquées
{chr(10).join(f'- {method.upper()}' for method in xai_methods)}

## Conclusion
Le modèle {model_name} a classifié le fichier comme **{prediction}** 
avec une confiance de **{format_confidence(confidence)}**.
    """
    
    return report
