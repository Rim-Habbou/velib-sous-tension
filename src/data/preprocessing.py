"""
Lecture et nettoyage du fichier brut Vélib'.

- load_raw : lecture du CSV compressé, sans modification ;
- clean : conversion des dates en heure de Paris et tri par station ;
- load_and_clean : les deux étapes à la suite.

La création de la cible et le découpage Train / Validation / Test sont dans
dataset.py. L'imputation des valeurs manquantes n'est pas faite ici : elle doit
être apprise sur le train uniquement, donc elle fait partie des modèles (train.py).
"""

import pandas as pd


def load_raw(filepath: str) -> pd.DataFrame:
    """Lit le fichier brut tel quel (pandas gère la compression .gz)."""
    return pd.read_csv(filepath)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convertit les dates et trie les relevés.

    - collected_at_utc : date du relevé, gardée en UTC pour calculer les écarts de temps ;
    - collected_at_paris : même date en heure locale, pour l'heure et le jour de la semaine ;
    - source_updated_at_paris : dernière mise à jour envoyée par la borne, en heure locale.
    """
    df = df.copy()

    df["collected_at_utc"] = pd.to_datetime(df["collected_at_utc"], utc=True)
    df["collected_at_paris"] = df["collected_at_utc"].dt.tz_convert("Europe/Paris")
    df["source_updated_at_paris"] = (
        pd.to_datetime(df["source_updated_at"], utc=True)
        .dt.tz_convert("Europe/Paris")
    )

    # Tri indispensable : les lags et la cible se calculent par décalage de lignes
    return df.sort_values(["station_code", "collected_at_paris"]).reset_index(drop=True)


def load_and_clean(filepath: str) -> pd.DataFrame:
    """Charge le fichier brut, convertit les dates en Europe/Paris et trie par station."""
    return clean(load_raw(filepath))
