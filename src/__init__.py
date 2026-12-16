"""
Vélib' sous tension : prévoir les stations en difficulté.

Organisation du paquet :
- src.data      : téléchargement, nettoyage, création de la cible et découpage ;
- src.features  : construction des variables explicatives ;
- src.models    : modèles de référence (baselines) ;
- src.utils     : métriques et outils d'évaluation.

Utilisation depuis un notebook (lancé dans notebooks/) :

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd().parent))

    from src.data import load_and_clean, filter_and_split
    from src.features import build_features
"""
