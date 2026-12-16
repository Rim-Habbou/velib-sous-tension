"""
Modèles de référence (baselines) pour la prédiction de pénurie à t + 30 min.

Deux références simples, sans apprentissage complexe, que tout modèle de
Machine Learning doit battre :

1. Persistance : on suppose que l'état actuel de la station ne change pas
   d'ici t + 30 min.
2. Taux historique : on prédit la fréquence de pénurie observée sur le train
   pour la même station, à la même heure et le même type de jour
   (semaine / week-end).
"""

import numpy as np
import pandas as pd

# Une station est en pénurie quand elle a strictement moins de 2 vélos.
SEUIL_PENURIE = 2


# ---------------------------------------------------------------------------
# 1. Baseline de persistance
# ---------------------------------------------------------------------------

def predict_persistence(df: pd.DataFrame, seuil: int = SEUIL_PENURIE) -> np.ndarray:
    """
    Prédit que la situation à t + 30 min sera la même qu'à l'instant t.

    Paramètres
    ----------
    df : DataFrame contenant la colonne 'bikes_available' (état à l'instant t).
    seuil : nombre de vélos en dessous duquel la station est en pénurie.

    Retour
    ------
    Tableau de 0 / 1 : 1 si la station est en pénurie à t, donc prédite
    en pénurie à t + 30 min.
    """
    return (df["bikes_available"] < seuil).astype(int).to_numpy()


# ---------------------------------------------------------------------------
# 2. Baseline du taux historique (station x heure x type de jour)
# ---------------------------------------------------------------------------

class HistoricalRateBaseline:
    """
    Prédit la probabilité de pénurie à partir de l'historique du train.

    Pour chaque combinaison (station, heure, week-end ou non), on calcule sur
    le train la proportion de lignes où la cible vaut 1. Cette proportion sert
    de probabilité prédite.

    Si une combinaison n'a jamais été vue sur le train, on se replie sur le
    taux moyen de la station, puis sur le taux global.

    L'interface reprend celle de scikit-learn (fit / predict_proba / predict)
    pour pouvoir l'évaluer comme les autres modèles.
    """

    # Colonnes qui définissent un « groupe » historique
    CLES = ["station_code", "heure", "is_weekend"]

    def __init__(self, seuil_decision: float = 0.5):
        # Seuil appliqué à la probabilité pour obtenir une prédiction 0 / 1.
        # À choisir sur la validation (le seuil 0,5 n'est pas adapté à ~12 %
        # de positifs).
        self.seuil_decision = seuil_decision

    @staticmethod
    def _preparer(df: pd.DataFrame) -> pd.DataFrame:
        """Extrait les colonnes utiles et ajoute l'heure locale (0 à 23)."""
        X = pd.DataFrame({
            "station_code": df["station_code"].to_numpy(),
            "heure": df["collected_at_paris"].dt.hour.to_numpy(),
            "is_weekend": (df["collected_at_paris"].dt.dayofweek >= 5).astype(int).to_numpy(),
        })
        return X

    def fit(self, df: pd.DataFrame, y) -> "HistoricalRateBaseline":
        """
        Apprend les taux de pénurie sur le jeu d'entraînement.

        À n'appeler qu'avec le train, sinon la cible de la validation ou du
        test fuirait dans la prédiction.
        """
        X = self._preparer(df)
        X["cible"] = np.asarray(y)

        # Taux par (station, heure, type de jour)
        self.taux_groupe_ = X.groupby(self.CLES)["cible"].mean()

        # Replis : taux par station, puis taux global
        self.taux_station_ = X.groupby("station_code")["cible"].mean()
        self.taux_global_ = X["cible"].mean()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Retourne un tableau (n, 2) : probabilité de la classe 0 et de la
        classe 1, comme les classifieurs de scikit-learn.
        """
        X = self._preparer(df)

        # Recherche du taux de chaque ligne dans la table apprise
        index = pd.MultiIndex.from_frame(X[self.CLES])
        proba = pd.Series(self.taux_groupe_.reindex(index).to_numpy(), index=X.index)

        # Combinaisons jamais vues : taux de la station, puis taux global
        proba = proba.fillna(X["station_code"].map(self.taux_station_))
        proba = proba.fillna(self.taux_global_)

        p1 = proba.to_numpy()
        return np.column_stack([1 - p1, p1])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Prédiction binaire : 1 si la probabilité dépasse le seuil de décision."""
        return (self.predict_proba(df)[:, 1] >= self.seuil_decision).astype(int)
