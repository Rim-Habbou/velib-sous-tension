"""
Chargement et préparation des données.

- load_raw, clean : lecture du fichier brut, puis conversion des dates et tri ;
- load_and_clean : les deux étapes à la suite ;
- filter_and_split : cible à t + 30 min et découpage Train / Validation / Test avec embargo.

Le téléchargement se lance à part, depuis la racine du projet :
    python src/data/download.py
"""

from .dataset import filter_and_split
from .preprocessing import clean, load_and_clean, load_raw

__all__ = ["load_raw", "clean", "load_and_clean", "filter_and_split"]
