"""
Modèles du projet.

- predict_persistence : baseline de persistance (l'état à t reste le même à t + 30 min) ;
- HistoricalRateBaseline : baseline du taux historique (station x heure x type de jour) ;
- SEUIL_PENURIE : nombre de vélos en dessous duquel une station est en pénurie (2).
"""

from .baselines import SEUIL_PENURIE, HistoricalRateBaseline, predict_persistence

__all__ = ["SEUIL_PENURIE", "predict_persistence", "HistoricalRateBaseline"]
