# Multimodal AI Explainability Platform

## Vue d'ensemble

Cette plateforme unifiée permet d'analyser et d'expliquer les prédictions de modèles d'intelligence artificielle pour deux modalités :
- **Images** : Classification d'images médicales et générales
- **Audio** : Détection de contenus audio authentiques vs générés

L'application offre une interface intuitive pour :
- Charger et analyser des fichiers multimédias
- Sélectionner parmi plusieurs architectures de réseaux de neurones
- Visualiser les explications via différentes techniques d'IA explicable (XAI)
- Comparer les résultats de plusieurs méthodes d'explicabilité

## Architecture du Projet

```
xai_multimodal_project/
│
├── app/
│   ├── main.py                    # Point d'entrée Streamlit
│   ├── navigation.py              # Gestionnaire de navigation
│   └── components/
│       ├── uploader.py            # Composants d'upload
│       ├── model_selector.py      # Sélection de modèles
│       └── visualizer.py          # Affichage des résultats
│
├── core/
│   ├── models/
│   │   ├── image_models.py        # Modèles pour images
│   │   ├── audio_models.py        # Modèles pour audio
│   │   └── model_registry.py      # Registre centralisé
│   │
│   ├── preprocessing/
│   │   ├── image_processor.py     # Traitement d'images
│   │   └── audio_processor.py     # Conversion audio → spectrogramme
│   │
│   └── explainability/
│       ├── gradient_cam.py        # Implémentation Grad-CAM
│       ├── lime_explainer.py      # Implémentation LIME
│       └── shap_explainer.py      # Implémentation SHAP
│
├── utils/
│   ├── config.py                  # Configuration globale
│   └── helpers.py                 # Fonctions utilitaires
│
└── data/                          # Données et modèles pré-entraînés
```

## Fonctionnalités Principales

### 1. Analyse Unitaire
- Upload d'un fichier (image ou audio)
- Sélection d'un modèle compatible
- Choix d'une méthode XAI
- Affichage de la prédiction avec confiance
- Visualisation de l'explication

### 2. Comparaison Multi-Méthodes
- Upload d'un fichier unique
- Sélection d'un modèle
- Application automatique des 3 méthodes XAI
- Affichage côte à côte des explications
- Analyse comparative des résultats

### 3. Gestion Intelligente de la Compatibilité
- Filtrage automatique des modèles selon le type d'entrée
- Adaptation dynamique des méthodes XAI disponibles
- Interface responsive selon les capacités

## Modèles Supportés

### Pour les Images
- **AlexNet** : Architecture classique pour classification
- **DenseNet** : Réseau dense pour reconnaissance fine

### Pour l'Audio
- **MobileNet** : Architecture légère et efficace
- **VGG16** : Architecture profonde éprouvée

## Méthodes d'Explicabilité

1. **Gradient-CAM** : Carte d'activation basée sur les gradients
2. **LIME** : Approximation locale par interprétation linéaire
3. **SHAP** : Valeurs de Shapley pour attribution des features

## Installation et Lancement

### Prérequis
- Python 3.8+
- pip

### Installation
```bash
# Cloner le repository
git clone [votre-repo]
cd xai_multimodal_project

# Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### Lancement
```bash
streamlit run app/main.py
```

L'application sera accessible à l'adresse `http://localhost:8501`

## Utilisation

1. **Choisir le mode** : Analyse simple ou Comparaison
2. **Upload** : Glisser-déposer votre fichier (format supporté : jpg, png, wav, mp3)
3. **Sélection** : Choisir un modèle dans la liste compatible
4. **Analyse** : Cliquer sur "Analyser" pour lancer le traitement
5. **Exploration** : Examiner les résultats et explications

## Notes Techniques

### Performance SHAP
Les explications SHAP peuvent nécessiter plus de temps de calcul en raison de l'attribution basée sur les gradients. Ceci est normal et attendu.

### Formats Audio
Les fichiers audio sont automatiquement convertis en spectrogrammes Mel avant traitement par les modèles.

### Inférence de Vérité Terrain
L'application tente d'extraire la classe réelle depuis le nom de fichier pour calculer des métriques de confusion (TP/FP/FN/TN).

## Développement

Ce projet a été développé dans le cadre d'un projet académique. Certaines portions ont bénéficié de l'assistance d'outils d'IA générative pour :
- Le refactoring et l'optimisation du code
- La résolution de bugs techniques
- La documentation

Toutes les décisions d'architecture et d'implémentation ont été prises par l'auteur du projet.

## Auteur

Développé dans le cadre d'un projet ESILV

## Licence

Projet académique - Usage éducatif uniquement
