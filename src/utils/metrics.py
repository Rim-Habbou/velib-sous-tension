"""
Outils d'évaluation communs à tous les notebooks de modélisation.

Contenu :
- meilleur_seuil : choix du seuil de décision qui maximise le F1 (sur la validation) ;
- rappel_nouvelles_penuries / fins_penurie_detectees : métriques de transitions,
  qui mesurent ce que la persistance ne peut pas voir ;
- evaluer : toutes les métriques d'un modèle dans un dictionnaire ;
- tableau : mise en forme d'une liste de résultats en DataFrame trié ;
- RegistreModeles : garde les modèles, seuils et scores choisis sur la validation
  pour les réappliquer tels quels sur le test.

Protocole rappelé : tous les choix (hyperparamètres, seuil) se font sur la
validation ; le test n'est évalué qu'une seule fois, avec des modèles figés.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


# ---------------------------------------------------------------------------
# 1. Seuil de décision
# ---------------------------------------------------------------------------

def meilleur_seuil(y_true, score) -> float:
    """
    Retourne le seuil de décision qui maximise le F1 de la classe 1.

    Avec ~12 % de pénuries, le seuil 0,5 utilisé par `predict` n'a rien de
    naturel. On teste donc tous les seuils possibles et on garde le meilleur.

    À appeler uniquement sur la validation : le seuil obtenu est ensuite
    figé et réutilisé tel quel sur le test.

    Paramètres
    ----------
    y_true : cibles réelles (0 / 1).
    score : score continu du modèle (probabilité de la classe 1).
    """
    precision, rappel, seuils = precision_recall_curve(y_true, score)

    # La courbe a un point de plus que de seuils : on retire le dernier point.
    precision, rappel = precision[:-1], rappel[:-1]

    # F1 pour chaque seuil (np.clip évite une division par zéro)
    f1 = 2 * precision * rappel / np.clip(precision + rappel, 1e-12, None)
    return float(seuils[int(np.argmax(f1))])


# ---------------------------------------------------------------------------
# 2. Métriques de transitions
# ---------------------------------------------------------------------------

def rappel_nouvelles_penuries(y_true, y_pred, persist) -> float:
    """
    Part des nouvelles pénuries détectées par le modèle.

    Une « nouvelle pénurie » est une ligne où la station n'est PAS en pénurie
    à t (persistance = 0) mais le sera à t + 30 min (cible = 1).
    La persistance vaut 0 sur cette métrique par construction.
    """
    y_true, y_pred, persist = np.asarray(y_true), np.asarray(y_pred), np.asarray(persist)
    nouvelles = (persist == 0) & (y_true == 1)
    return float(y_pred[nouvelles].mean())


def fins_penurie_detectees(y_true, y_pred, persist) -> float:
    """
    Part des fins de pénurie correctement anticipées.

    Une « fin de pénurie » est une ligne où la station est en pénurie à t
    (persistance = 1) mais ne l'est plus à t + 30 min (cible = 0).
    Le modèle a raison s'il prédit 0. La persistance vaut 0 par construction.
    """
    y_true, y_pred, persist = np.asarray(y_true), np.asarray(y_pred), np.asarray(persist)
    fins = (persist == 1) & (y_true == 0)
    return float((y_pred[fins] == 0).mean())


# ---------------------------------------------------------------------------
# 3. Évaluation d'un modèle
# ---------------------------------------------------------------------------

def evaluer(nom, y_true, y_pred, score=None, persist=None) -> dict:
    """
    Calcule les métriques de la classe 1 (pénurie) pour un modèle.

    Paramètres
    ----------
    nom : nom du modèle (sert d'index dans les tableaux).
    y_true : cibles réelles (0 / 1).
    y_pred : prédictions binaires (0 / 1).
    score : score continu, facultatif. S'il est donné, on calcule la PR-AUC.
    persist : prédictions de la persistance, facultatif. Si elles sont
              données, on ajoute les deux métriques de transitions.

    Retour
    ------
    Dictionnaire {nom de la métrique: valeur}.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)

    resultat = {
        "modèle": nom,
        "F1": f1_score(y_true, y_pred),
        "Précision": precision_score(y_true, y_pred, zero_division=0),
        "Rappel": recall_score(y_true, y_pred),
        # PR-AUC : qualité du score sur tous les seuils (nécessite un score continu)
        "PR-AUC": average_precision_score(y_true, score) if score is not None else np.nan,
    }

    if persist is not None:
        resultat["Rappel nouvelles pénuries"] = rappel_nouvelles_penuries(y_true, y_pred, persist)
        resultat["Fins de pénurie détectées"] = fins_penurie_detectees(y_true, y_pred, persist)

    return resultat


def tableau(resultats) -> pd.DataFrame:
    """Transforme une liste de résultats (dictionnaires) en DataFrame trié par F1 décroissant."""
    return pd.DataFrame(resultats).set_index("modèle").sort_values("F1", ascending=False)


# ---------------------------------------------------------------------------
# 4. Registre des modèles (validation → test)
# ---------------------------------------------------------------------------

class RegistreModeles:
    """
    Garde tout ce qui est choisi sur la validation pour le réutiliser sur le test.

    Pour chaque modèle enregistré, on conserve :
    - le modèle entraîné ;
    - son score continu sur la validation ;
    - le seuil de décision choisi sur la validation (puis figé) ;
    - ses données d'entrée de validation et de test (chaque modèle peut
      utiliser ses propres variables).

    Exemple
    -------
    >>> registre = RegistreModeles(y_val, persist_val)
    >>> registre.ajouter_reference("Persistance", persist_val)
    >>> registre.enregistrer("Forêt", rf, X_val, X_test)
    >>> registre.tableau_validation()
    >>> registre.evaluer_test(y_test, persist_test)   # une seule fois, à la fin
    """

    def __init__(self, y_val, persist_val=None):
        self.y_val = np.asarray(y_val)
        self.persist_val = None if persist_val is None else np.asarray(persist_val)

        self.resultats_val = []   # une ligne de métriques par modèle
        self.modeles = {}         # nom -> modèle entraîné
        self.scores_val = {}      # nom -> score continu sur la validation
        self.seuils = {}          # nom -> seuil figé (choisi sur la validation)
        self.entrees_val = {}     # nom -> données d'entrée (validation)
        self.entrees_test = {}    # nom -> données d'entrée (test)
        self.references = {}      # nom -> prédictions d'une règle sans modèle (validation)

    def ajouter_reference(self, nom, y_pred_val):
        """
        Ajoute une règle sans score ni modèle (ex. la persistance).

        Elle apparaît dans le tableau de validation, mais pas dans
        evaluer_test : ses prédictions de test sont à fournir à ce moment-là.
        """
        self.references[nom] = np.asarray(y_pred_val)
        resultat = evaluer(nom, self.y_val, y_pred_val, persist=self.persist_val)
        self.resultats_val.append({**resultat, "seuil": np.nan})

    def enregistrer(self, nom, modele, X_val, X_test, seuil=None, score_val=None):
        """
        Évalue un modèle entraîné sur la validation et le garde pour le test.

        Paramètres
        ----------
        nom : nom du modèle.
        modele : modèle déjà entraîné, avec une méthode predict_proba.
        X_val, X_test : données d'entrée du modèle pour la validation et le test.
        seuil : seuil de décision imposé (ex. 0.5). Par défaut, on prend celui
                qui maximise le F1 sur la validation.
        score_val : score de validation déjà calculé, pour éviter de le
                    recalculer (utile pour le k-PPV, lent à prédire).
        """
        if score_val is None:
            score_val = modele.predict_proba(X_val)[:, 1]
        if seuil is None:
            seuil = meilleur_seuil(self.y_val, score_val)

        y_pred = (score_val >= seuil).astype(int)

        # Mémorisation de tout ce qui servira sur le test
        self.modeles[nom] = modele
        self.scores_val[nom] = score_val
        self.seuils[nom] = seuil
        self.entrees_val[nom] = X_val
        self.entrees_test[nom] = X_test

        resultat = evaluer(nom, self.y_val, y_pred, score_val, self.persist_val)
        self.resultats_val.append({**resultat, "seuil": seuil})

    def tableau_validation(self) -> pd.DataFrame:
        """Tableau des résultats de validation, trié par F1 décroissant."""
        return tableau(self.resultats_val)

    def predire_test(self, nom) -> tuple[np.ndarray, np.ndarray]:
        """Retourne (score, prédiction binaire) d'un modèle enregistré sur le test, avec son seuil figé."""
        score = self.modeles[nom].predict_proba(self.entrees_test[nom])[:, 1]
        return score, (score >= self.seuils[nom]).astype(int)

    def evaluer_test(self, y_test, persist_test=None, references_test=None) -> pd.DataFrame:
        """
        Évaluation finale sur le test, à n'appeler qu'une seule fois.

        Paramètres
        ----------
        y_test : cibles réelles du test.
        persist_test : prédictions de la persistance sur le test (pour les
                       métriques de transitions et la colonne « Δ F1 »).
        references_test : dictionnaire {nom: prédictions de test} pour les
                          règles ajoutées avec ajouter_reference. Si absent,
                          la persistance est ajoutée automatiquement sous le
                          nom « Persistance » quand persist_test est donné.

        Retour
        ------
        DataFrame trié par F1, avec l'écart de F1 par rapport à la persistance
        quand elle est présente.
        """
        if references_test is None:
            references_test = {} if persist_test is None else {"Persistance": persist_test}

        # Règles sans modèle (persistance…)
        resultats = [evaluer(nom, y_test, pred, persist=persist_test)
                     for nom, pred in references_test.items()]

        # Modèles enregistrés, avec leur seuil figé
        for nom in self.modeles:
            score, y_pred = self.predire_test(nom)
            resultats.append({**evaluer(nom, y_test, y_pred, score, persist_test),
                              "seuil": self.seuils[nom]})

        tab = tableau(resultats)
        if "Persistance" in tab.index:
            tab.insert(1, "Δ F1 vs persistance", tab["F1"] - tab.loc["Persistance", "F1"])
        return tab
