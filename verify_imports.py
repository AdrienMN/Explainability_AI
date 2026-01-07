#!/usr/bin/env python3
"""
Script de vérification de la cohérence des imports
"""

import sys
from pathlib import Path
import re

# Ajouter le répertoire racine au path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def check_imports_consistency():
    """Vérifie que tous les imports correspondent aux fonctions définies"""
    
    print("=" * 60)
    print("VÉRIFICATION DE LA COHÉRENCE DES IMPORTS")
    print("=" * 60)
    
    # 1. Extraire les fonctions définies dans helpers.py
    helpers_file = project_root / "utils" / "helpers.py"
    
    if not helpers_file.exists():
        print(f"❌ Fichier helpers.py non trouvé à {helpers_file}")
        return False
    
    with open(helpers_file, 'r', encoding='utf-8') as f:
        helpers_content = f.read()
    
    # Trouver toutes les fonctions définies
    defined_functions = set()
    for match in re.finditer(r'^def ([a-zA-Z_][a-zA-Z0-9_]*)\(', helpers_content, re.MULTILINE):
        func_name = match.group(1)
        if not func_name.startswith('_'):  # Exclure les fonctions privées
            defined_functions.add(func_name)
    
    print(f"\n✅ Fonctions définies dans helpers.py ({len(defined_functions)}):")
    for func in sorted(defined_functions):
        print(f"   - {func}")
    
    # 2. Trouver tous les fichiers Python qui importent de helpers
    app_dir = project_root / "app"
    python_files = list(app_dir.rglob("*.py"))
    
    imported_functions = {}
    all_valid = True
    
    print(f"\n📋 Vérification des imports dans {len(python_files)} fichiers:")
    
    for py_file in python_files:
        with open(py_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Chercher les imports de utils.helpers
        import_pattern = r'from utils\.helpers import ([^\n]+)'
        matches = re.findall(import_pattern, content)
        
        if matches:
            relative_path = py_file.relative_to(project_root)
            print(f"\n   {relative_path}:")
            
            for match in matches:
                # Nettoyer et séparer les imports
                imports = [imp.strip() for imp in match.split(',')]
                
                for imp in imports:
                    # Gérer les imports avec alias (as)
                    if ' as ' in imp:
                        imp = imp.split(' as ')[0].strip()
                    
                    # Vérifier si la fonction existe
                    if imp in defined_functions:
                        print(f"      ✅ {imp}")
                    else:
                        print(f"      ❌ {imp} - FONCTION NON TROUVÉE DANS helpers.py")
                        all_valid = False
                    
                    # Comptabiliser
                    if imp not in imported_functions:
                        imported_functions[imp] = []
                    imported_functions[imp].append(str(relative_path))
    
    # 3. Résumé
    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)
    
    print(f"\n📊 Statistiques:")
    print(f"   - Fonctions définies: {len(defined_functions)}")
    print(f"   - Fonctions importées: {len(imported_functions)}")
    print(f"   - Fichiers analysés: {len(python_files)}")
    
    # Fonctions importées
    print(f"\n📥 Fonctions importées et leurs utilisations:")
    for func, files in sorted(imported_functions.items()):
        status = "✅" if func in defined_functions else "❌"
        print(f"   {status} {func} ({len(files)} fichier(s))")
        for file in files:
            print(f"      └─ {file}")
    
    # Fonctions non utilisées
    unused = defined_functions - set(imported_functions.keys())
    if unused:
        print(f"\n⚠️  Fonctions définies mais non importées ({len(unused)}):")
        for func in sorted(unused):
            print(f"   - {func}")
    
    print("\n" + "=" * 60)
    if all_valid:
        print("✅ TOUS LES IMPORTS SONT VALIDES !")
        print("Tous les imports correspondent à des fonctions définies.")
    else:
        print("❌ DES IMPORTS INVALIDES ONT ÉTÉ TROUVÉS")
        print("Certains imports ne correspondent pas aux fonctions définies.")
    print("=" * 60 + "\n")
    
    return all_valid


def check_function_signatures():
    """Vérifie les signatures des fonctions principales"""
    
    print("\n" + "=" * 60)
    print("VÉRIFICATION DES SIGNATURES DE FONCTIONS")
    print("=" * 60)
    
    try:
        from utils import helpers
        
        # Fonctions critiques à vérifier
        critical_functions = [
            ('detect_file_type', 1),
            ('extract_ground_truth', 2),
            ('compute_confusion_metrics', 2),
            ('format_confidence', 1),
            ('validate_upload', 2),
        ]
        
        print("\n✅ Fonctions critiques vérifiées:")
        
        all_exist = True
        for func_name, expected_params in critical_functions:
            if hasattr(helpers, func_name):
                func = getattr(helpers, func_name)
                import inspect
                sig = inspect.signature(func)
                actual_params = len([p for p in sig.parameters.values() 
                                   if p.default == inspect.Parameter.empty])
                
                status = "✅" if actual_params >= expected_params or len(sig.parameters) >= expected_params else "⚠️"
                print(f"   {status} {func_name}{sig}")
            else:
                print(f"   ❌ {func_name} - NON TROUVÉE")
                all_exist = False
        
        return all_exist
        
    except Exception as e:
        print(f"❌ Erreur lors de la vérification: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "#" * 60)
    print("# VÉRIFICATION DE LA COHÉRENCE DU PROJET")
    print("#" * 60 + "\n")
    
    # Test 1: Cohérence des imports
    imports_ok = check_imports_consistency()
    
    # Test 2: Signatures de fonctions
    signatures_ok = check_function_signatures()
    
    # Résultat final
    print("\n" + "#" * 60)
    print("# RÉSULTAT FINAL")
    print("#" * 60)
    
    if imports_ok and signatures_ok:
        print("\n🎉 TOUS LES TESTS SONT PASSÉS !")
        print("Le projet est cohérent et prêt à être utilisé.")
    else:
        print("\n⚠️ CERTAINES VÉRIFICATIONS ONT ÉCHOUÉ")
        if not imports_ok:
            print("   - Des imports ne correspondent pas aux fonctions définies")
        if not signatures_ok:
            print("   - Des signatures de fonctions sont problématiques")
    
    print("\n" + "#" * 60 + "\n")
    
    sys.exit(0 if (imports_ok and signatures_ok) else 1)
