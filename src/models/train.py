"""
Entraînement des modèles de prédiction de pénurie à t + 30 min.

Reprend les modèles des notebooks 02 (Bayes naïf) et 03 (arbres, boosting, k-PPV)
avec les hyperparamètres retenus dans ces notebooks. Les grilles de recherche
restent dans les notebooks : ici, on entraîne directement les configurations choisies.

Étapes :
1. préparer les données (Train / Validation) ;
2. entraîner chaque modèle sur le Train ;
3. choisir le seuil de décision de chaque modèle sur la Validation ;
4. garder le champion (meilleur F1 de validation) et le sauvegarder ;
5. enregistrer le tableau et la figure de validation dans reports/figures/.

Le Test n'est jamais utilisé dans ce fichier.

Utilisation, depuis la racine du projet :
    python -m src.models.train
    python -m src.models.train --train-val    # champion ré-entraîné sur Train + Validation
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data.dataset import filter_and_split, load_and_clean
from src.features.build_features import build_features
from src.models.baselines import predict_persistence
from src.utils.affichage import afficher_resultats, sauvegarder_resultats
from src.utils.figures import FIGURES_DIR, figure_validation, sauvegarder_figure
from src.utils.metrics import evaluer, meilleur_seuil, tableau

# Chemins (indépendants du dossier depuis lequel le script est lancé)
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "velib-2026-10-08.csv.gz"
MODEL_PATH = ROOT / "models" / "champion.joblib"

SEED = 42

# Variables explicatives (aucune information postérieure à t)
FEATURES = [
    "capacity", "bikes_available", "mechanical_bikes", "electric_bikes",
    "docks_available", "latitude", "longitude",
    "is_installed", "is_renting", "is_returning",
    "bikes_lag_15m", "diff_bikes_15m",
    "bikes_lag_30m", "diff_bikes_30m",
    "bikes_lag_60m", "diff_bikes_60m",
    "fill_rate", "elec_ratio", "meca_ratio", "freshness_min",
    "hour_float", "hour_sin", "hour_cos", "dayofweek", "is_weekend",
]

# Le k-PPV utilise moins de variables : chaque variable peu utile brouille les distances
FEATURES_KNN = [
    "bikes_available", "fill_rate", "capacity",
    "diff_bikes_15m", "diff_bikes_30m", "diff_bikes_60m",
]


# ---------------------------------------------------------------------------
# 1. Données
# ---------------------------------------------------------------------------

def preparer_donnees(chemin=DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nettoyage, variables explicatives, puis découpage : retourne (train, validation, test)."""
    df = load_and_clean(chemin)
    df = build_features(df)
    return filter_and_split(df)


# ---------------------------------------------------------------------------
# 2. Modèles
# ---------------------------------------------------------------------------

def creer_modeles() -> dict:
    """
    Retourne les modèles à entraîner : {nom: (modèle non entraîné, variables utilisées)}.

    Les arbres et le boosting gèrent les valeurs manquantes des lags. Le Bayes
    naïf et le k-PPV ne les acceptent pas : on impute par la médiane du train.
    """
    return {
        "Bayes naïf": (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianNB()),
            FEATURES,
        ),
        "Arbre de décision": (
            DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=SEED),
            FEATURES,
        ),
        "Forêt aléatoire": (
            RandomForestClassifier(n_estimators=200, max_samples=0.5, min_samples_leaf=20,
                                   max_features=0.5, n_jobs=-1, random_state=SEED),
            FEATURES,
        ),
        # Early stopping désactivé : il validerait sur des lignes tirées au hasard dans
        # le train, presque identiques à leurs voisines dans le temps.
        "HGB réglé": (
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
                                           min_samples_leaf=200, l2_regularization=1.0,
                                           early_stopping=False, random_state=SEED),
            FEATURES,
        ),
        "k-PPV": (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          KNeighborsClassifier(n_neighbors=201, n_jobs=-1)),
            FEATURES_KNN,
        ),
    }


# ---------------------------------------------------------------------------
# 3. Entraînement et choix du champion
# ---------------------------------------------------------------------------

def entrainer_modeles(train_df, val_df) -> tuple[dict, pd.DataFrame, dict]:
    """
    Entraîne chaque modèle sur le train et choisit son seuil sur la validation.

    Retour
    ------
    entraines : {nom: {"nom", "modele", "variables", "seuil"}}
    resultats : tableau des métriques de validation, trié par F1 décroissant.
    scores : {nom: score continu sur la validation}, pour les figures.
    """
    y_train, y_val = train_df["cible"].to_numpy(), val_df["cible"].to_numpy()

    # La persistance sert de référence à battre
    persist_val = predict_persistence(val_df)
    lignes = [{**evaluer("Persistance", y_val, persist_val, persist=persist_val), "seuil": np.nan}]

    entraines, scores = {}, {}
    for nom, (modele, variables) in creer_modeles().items():
        debut = time.time()
        modele.fit(train_df[variables], y_train)

        # Seuil choisi sur la validation, puis figé
        score = modele.predict_proba(val_df[variables])[:, 1]
        seuil = meilleur_seuil(y_val, score)
        y_pred = (score >= seuil).astype(int)

        entraines[nom] = {"nom": nom, "modele": modele, "variables": variables, "seuil": seuil}
        scores[nom] = score
        lignes.append({**evaluer(nom, y_val, y_pred, score, persist_val), "seuil": seuil})
        print(f"{nom:<18} : {time.time() - debut:.1f} s")

    return entraines, tableau(lignes), scores


def choisir_champion(entraines, resultats) -> dict:
    """Retourne le modèle entraîné qui a le meilleur F1 de validation (hors persistance)."""
    return entraines[resultats.loc[list(entraines), "F1"].idxmax()]


def reentrainer_train_val(champion, train_df, val_df) -> dict:
    """
    Ré-entraîne le champion sur Train + Validation, pour profiter des données récentes.

    Le seuil reste celui choisi sur la validation : il ne peut plus être
    recalculé, puisque la validation fait maintenant partie de l'entraînement.
    """
    complet = pd.concat([train_df, val_df])
    modele, variables = creer_modeles()[champion["nom"]]
    modele.fit(complet[variables], complet["cible"].to_numpy())
    return {**champion, "modele": modele}


def sauvegarder(champion, chemin=MODEL_PATH) -> None:
    """Enregistre le modèle avec ses variables et son seuil, nécessaires pour prédire."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, chemin)
    print(f"Modèle sauvegardé : {chemin}")


def enregistrer_sorties(resultats, entraines, scores, val_df, dossier=FIGURES_DIR) -> None:
    """Enregistre le tableau (CSV + texte) et la figure de validation dans reports/figures/."""
    titre = "Résultats sur la validation"
    fichiers = sauvegarder_resultats(resultats, titre, Path(dossier) / "validation_resultats")

    seuils = {nom: e["seuil"] for nom, e in entraines.items()}
    fig = figure_validation(val_df["cible"].to_numpy(), scores, seuils, predict_persistence(val_df))
    fichiers.append(sauvegarder_figure(fig, "validation_modeles", dossier))
    plt.close(fig)   # pas de fenêtre ici : seul predict.py en ouvre une

    print("Sorties enregistrées : " + ", ".join(str(f) for f in fichiers))


# ---------------------------------------------------------------------------
# 4. Script
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Entraîne les modèles et sauvegarde le champion.")
    parser.add_argument("--train-val", action="store_true",
                        help="ré-entraîne le champion sur Train + Validation avant de le sauvegarder")
    parser.add_argument("--sortie", default=MODEL_PATH, help="fichier où enregistrer le modèle")
    args = parser.parse_args()

    print("Préparation des données...")
    train_df, val_df, _ = preparer_donnees()   # le test n'est pas utilisé ici

    print("\nEntraînement des modèles...")
    entraines, resultats, scores = entrainer_modeles(train_df, val_df)
    print()
    afficher_resultats(resultats, "Résultats sur la validation")
    enregistrer_sorties(resultats, entraines, scores, val_df)

    champion = choisir_champion(entraines, resultats)
    print(f"\nChampion : {champion['nom']} (seuil = {champion['seuil']:.4f})")

    if args.train_val:
        print("Ré-entraînement sur Train + Validation...")
        champion = reentrainer_train_val(champion, train_df, val_df)

    sauvegarder(champion, args.sortie)


if __name__ == "__main__":
    main()
