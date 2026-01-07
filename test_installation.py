"""
Script de test pour vérifier l'installation et les imports
"""

import sys
from pathlib import Path

# Ajouter le répertoire racine au path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Teste que tous les modules peuvent être importés"""
    
    print("=" * 60)
    print("TEST D'IMPORTATION DES MODULES")
    print("=" * 60)
    
    tests = []
    
    # Test 1: Configuration
    try:
        from utils import config, helpers
        print("✅ utils.config et utils.helpers")
        tests.append(True)
    except Exception as e:
        print(f"❌ utils : {e}")
        tests.append(False)
    
    # Test 2: Preprocessing
    try:
        from core.preprocessing import ImageProcessor, AudioProcessor
        print("✅ core.preprocessing (ImageProcessor, AudioProcessor)")
        tests.append(True)
    except Exception as e:
        print(f"❌ core.preprocessing : {e}")
        tests.append(False)
    
    # Test 3: Models
    try:
        from core.models import ImageClassificationModel, AudioClassificationModel, get_registry
        print("✅ core.models (Models et Registry)")
        tests.append(True)
    except Exception as e:
        print(f"❌ core.models : {e}")
        tests.append(False)
    
    # Test 4: Explainability
    try:
        from core.explainability import GradientCAM, LIMEExplainer, SHAPExplainer
        print("✅ core.explainability (GradCAM, LIME, SHAP)")
        tests.append(True)
    except Exception as e:
        print(f"❌ core.explainability : {e}")
        tests.append(False)
    
    # Test 5: App components
    try:
        from app.components import uploader, model_selector, visualizer
        print("✅ app.components")
        tests.append(True)
    except Exception as e:
        print(f"❌ app.components : {e}")
        tests.append(False)
    
    # Test 6: Pages
    try:
        from app.pages import inference_page, comparison_page
        print("✅ app.pages")
        tests.append(True)
    except Exception as e:
        print(f"❌ app.pages : {e}")
        tests.append(False)
    
    print("\n" + "=" * 60)
    success_count = sum(tests)
    total_count = len(tests)
    print(f"RÉSULTAT : {success_count}/{total_count} tests réussis")
    
    if success_count == total_count:
        print("✅ Tous les imports fonctionnent correctement !")
    else:
        print("⚠️ Certains imports ont échoué. Vérifiez les erreurs ci-dessus.")
    
    print("=" * 60)
    
    return success_count == total_count


def test_dependencies():
    """Teste que les dépendances principales sont installées"""
    
    print("\n" + "=" * 60)
    print("TEST DES DÉPENDANCES")
    print("=" * 60)
    
    dependencies = [
        'streamlit',
        'torch',
        'torchvision',
        'numpy',
        'pandas',
        'matplotlib',
        'PIL',
        'cv2',
        'librosa',
        'lime',
        'shap'
    ]
    
    missing = []
    
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✅ {dep}")
        except ImportError:
            print(f"❌ {dep} - NON INSTALLÉ")
            missing.append(dep)
    
    print("\n" + "=" * 60)
    if missing:
        print(f"⚠️ Dépendances manquantes : {', '.join(missing)}")
        print("Installez-les avec : pip install -r requirements.txt")
    else:
        print("✅ Toutes les dépendances sont installées !")
    print("=" * 60)
    
    return len(missing) == 0


def test_directory_structure():
    """Vérifie que la structure de répertoires est correcte"""
    
    print("\n" + "=" * 60)
    print("TEST DE LA STRUCTURE DE RÉPERTOIRES")
    print("=" * 60)
    
    required_dirs = [
        'app',
        'app/components',
        'app/pages',
        'core',
        'core/models',
        'core/preprocessing',
        'core/explainability',
        'utils',
        'data',
        'data/models',
        'data/audio',
        'data/images'
    ]
    
    all_exist = True
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print(f"✅ {dir_path}/")
        else:
            print(f"❌ {dir_path}/ - MANQUANT")
            all_exist = False
    
    print("\n" + "=" * 60)
    if all_exist:
        print("✅ Toute la structure de répertoires est en place !")
    else:
        print("⚠️ Certains répertoires sont manquants.")
    print("=" * 60)
    
    return all_exist


def test_config():
    """Teste la configuration"""
    
    print("\n" + "=" * 60)
    print("TEST DE LA CONFIGURATION")
    print("=" * 60)
    
    try:
        from utils.config import MODEL_CONFIGS, XAI_METHODS, SUPPORTED_FORMATS
        
        print(f"✅ Modèles images : {list(MODEL_CONFIGS['image'].keys())}")
        print(f"✅ Modèles audio : {list(MODEL_CONFIGS['audio'].keys())}")
        print(f"✅ Méthodes XAI : {list(XAI_METHODS.keys())}")
        print(f"✅ Formats images : {SUPPORTED_FORMATS['image']}")
        print(f"✅ Formats audio : {SUPPORTED_FORMATS['audio']}")
        
        print("\n" + "=" * 60)
        print("✅ Configuration chargée correctement !")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"❌ Erreur de configuration : {e}")
        print("=" * 60)
        return False


def run_all_tests():
    """Execute tous les tests"""
    
    print("\n" + "#" * 60)
    print("# TESTS DU PROJET XAI MULTIMODAL")
    print("#" * 60 + "\n")
    
    results = {}
    
    results['dependencies'] = test_dependencies()
    results['structure'] = test_directory_structure()
    results['config'] = test_config()
    results['imports'] = test_imports()
    
    print("\n" + "#" * 60)
    print("# RÉSUMÉ DES TESTS")
    print("#" * 60)
    
    for test_name, passed in results.items():
        status = "✅ RÉUSSI" if passed else "❌ ÉCHOUÉ"
        print(f"{test_name.upper()}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "#" * 60)
    if all_passed:
        print("🎉 TOUS LES TESTS SONT PASSÉS !")
        print("Vous pouvez lancer l'application avec :")
        print("    streamlit run app/main.py")
    else:
        print("⚠️ CERTAINS TESTS ONT ÉCHOUÉ")
        print("Veuillez corriger les erreurs avant de lancer l'application.")
    print("#" * 60 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
