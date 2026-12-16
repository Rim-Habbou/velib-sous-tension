"""
Outils communs : métriques et évaluation des modèles.

- meilleur_seuil : seuil qui maximise le F1 (à choisir sur la validation) ;
- evaluer : F1, précision, rappel, PR-AUC et métriques de transitions ;
- tableau : liste de résultats -> DataFrame trié par F1 ;
- RegistreModeles : garde modèles et seuils figés sur la validation pour le test.
"""

from .metrics import (
    RegistreModeles,
    evaluer,
    fins_penurie_detectees,
    meilleur_seuil,
    rappel_nouvelles_penuries,
    tableau,
)

__all__ = [
    "meilleur_seuil",
    "rappel_nouvelles_penuries",
    "fins_penurie_detectees",
    "evaluer",
    "tableau",
    "RegistreModeles",
]
