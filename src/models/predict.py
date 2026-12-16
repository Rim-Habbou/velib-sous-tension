"""
Prédiction des pénuries à t + 30 min avec le modèle sauvegardé par train.py.

Étapes :
1. charger le champion (modèle, variables, seuil) ;
2. prédire la probabilité de pénurie et la décision 0 / 1 ;
3. évaluer sur le Test, par rapport à la persistance ;
4. afficher le tableau et la figure, et les enregistrer dans reports/figures/.

Rien n'est choisi ici : le modèle et son seuil sont figés par train.py. Le Test
sert uniquement à mesurer la performance finale, pas à modifier le modèle.

Utilisation, depuis la racine du projet (après python -m src.models.train) :
    python -m src.models.predict
    python -m src.models.predict --sortie predictions.csv    # enregistre aussi les prédictions
    python -m src.models.predict --sans-fenetre              # figure enregistrée, sans fenêtre
"""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.models.baselines import predict_persistence
from src.models.train import MODEL_PATH, preparer_donnees
from src.utils.affichage import afficher_resultats, sauvegarder_resultats
from src.utils.figures import FIGURES_DIR, figure_test, sauvegarder_figure
from src.utils.metrics import evaluer, tableau


# ---------------------------------------------------------------------------
# 1. Chargement du modèle
# ---------------------------------------------------------------------------

def charger_modele(chemin=MODEL_PATH) -> dict:
    """
    Charge le champion : {"nom", "modele", "variables", "seuil"}.

    Un fichier joblib peut exécuter du code à l'ouverture : ne charger que des
    modèles créés par train.py.
    """
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {chemin}\nLancer d'abord : python -m src.models.train"
        )
    return joblib.load(chemin)


# ---------------------------------------------------------------------------
# 2. Prédiction
# ---------------------------------------------------------------------------

def predire(df: pd.DataFrame, champion: dict) -> pd.DataFrame:
    """
    Prédit l'état de chaque station 30 minutes après chaque relevé.

    Paramètres
    ----------
    df : relevés passés par load_and_clean puis build_features.
         La colonne 'cible' n'est pas nécessaire.
    champion : dictionnaire retourné par charger_modele.

    Retour
    ------
    DataFrame avec le même index que df :
    - station_code, name, collected_at_paris, bikes_available : le relevé à t ;
    - proba_penurie : score du modèle (entre 0 et 1) ;
    - prediction : 1 si une pénurie est prévue à t + 30 min, 0 sinon.
    """
    proba = champion["modele"].predict_proba(df[champion["variables"]])[:, 1]

    resultat = df[["station_code", "name", "collected_at_paris", "bikes_available"]].copy()
    resultat["proba_penurie"] = proba
    resultat["prediction"] = (proba >= champion["seuil"]).astype(int)
    return resultat


# ---------------------------------------------------------------------------
# 3. Évaluation sur le test
# ---------------------------------------------------------------------------

def evaluer_predictions(df: pd.DataFrame, predictions: pd.DataFrame, nom: str) -> pd.DataFrame:
    """Compare les prédictions du modèle à la persistance (df doit contenir 'cible')."""
    y_true = df["cible"].to_numpy()
    persist = predict_persistence(df)

    resultats = tableau([
        evaluer("Persistance", y_true, persist, persist=persist),
        evaluer(nom, y_true, predictions["prediction"], predictions["proba_penurie"], persist),
    ])

    # Gain de F1 par rapport à la référence à battre
    ecart = resultats["F1"] - resultats.loc["Persistance", "F1"]
    resultats.insert(1, "Δ F1 vs persistance", ecart)
    return resultats


# ---------------------------------------------------------------------------
# 4. Script
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prédit et évalue le champion sur le test.")
    parser.add_argument("--modele", default=MODEL_PATH, help="fichier du modèle à charger")
    parser.add_argument("--sortie", help="fichier CSV où enregistrer les prédictions (facultatif)")
    parser.add_argument("--sans-fenetre", action="store_true",
                        help="enregistre la figure sans ouvrir de fenêtre")
    args = parser.parse_args()

    champion = charger_modele(args.modele)
    print(f"Modèle : {champion['nom']} (seuil = {champion['seuil']:.4f})")

    print("Préparation des données...")
    _, _, test_df = preparer_donnees()

    predictions = predire(test_df, champion)
    resultats = evaluer_predictions(test_df, predictions, champion["nom"])

    # Tableau dans le terminal + copies CSV et texte
    titre = f"Résultats sur le test ({len(test_df)} lignes)"
    print()
    afficher_resultats(resultats, titre)
    fichiers = sauvegarder_resultats(resultats, titre, FIGURES_DIR / "test_resultats")

    # Tableau de bord du champion
    fig = figure_test(test_df["cible"], predictions["proba_penurie"], champion["seuil"],
                      predict_persistence(test_df), test_df["collected_at_paris"].dt.hour, champion["nom"])
    fichiers.append(sauvegarder_figure(fig, "test_champion"))
    print("Sorties enregistrées : " + ", ".join(str(f) for f in fichiers))

    if args.sortie:
        # La cible est ajoutée pour pouvoir analyser les erreurs ensuite
        predictions.assign(cible=test_df["cible"]).to_csv(args.sortie, index=False)
        print(f"\nPrédictions enregistrées : {args.sortie}")

    # Fenêtre en dernier : le script reste ouvert tant qu'elle n'est pas fermée
    if args.sans_fenetre:
        plt.close(fig)
    else:
        print("Fermer la fenêtre pour terminer.")
        plt.show()


if __name__ == "__main__":
    main()
