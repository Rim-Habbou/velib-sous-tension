"""
Figures de résultats, enregistrées dans reports/figures/.

- figure_validation : comparaison des modèles sur la validation
  (F1 de chaque modèle par rapport à la persistance, courbes précision–rappel) ;
- figure_test : tableau de bord du champion sur le test
  (métriques, courbe précision–rappel, matrice de confusion, F1 par heure) ;
- sauvegarder_figure : enregistrement en PNG.

Couleurs : chaque modèle garde la même couleur sur toutes les figures, la
persistance (référence) est toujours en gris.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

# Dossier des sorties (à la racine du projet)
FIGURES_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

# Palette catégorielle (ordre fixe, testé pour les daltonismes)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COULEURS_MODELES = {
    "HGB réglé": PALETTE[0],
    "Forêt aléatoire": PALETTE[1],
    "Arbre de décision": PALETTE[2],
    "k-PPV": PALETTE[3],
    "Bayes naïf": PALETTE[4],
}
COULEUR_REFERENCE = "#8a8a8a"   # persistance
TEXTE = "#191919"
TEXTE_SECONDAIRE = "#666666"
GRILLE = "#e6e6e6"

# Dégradé d'une seule teinte (bleu) pour la matrice de confusion
DEGRADE_BLEU = ListedColormap(["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


# ---------------------------------------------------------------------------
# Outils de mise en forme
# ---------------------------------------------------------------------------

def couleur(nom: str, rang: int = 0) -> str:
    """Couleur d'un modèle : fixe pour les modèles connus, sinon prise dans la palette."""
    return COULEURS_MODELES.get(nom, PALETTE[rang % len(PALETTE)])


def _style(ax, grille: str = "y"):
    """Axes discrets : pas de cadre haut / droite, grille légère derrière les données."""
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(GRILLE)
    ax.tick_params(colors=TEXTE_SECONDAIRE, labelcolor=TEXTE)
    if grille:
        ax.grid(axis=grille, color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXTE)


def _point_persistance(ax, y_true, persist):
    """Place la persistance sur une courbe précision–rappel (elle n'a pas de score, donc un seul point)."""
    ax.scatter(recall_score(y_true, persist), precision_score(y_true, persist), marker="*", s=260,
               color=COULEUR_REFERENCE, edgecolor="white", linewidth=1.5, zorder=5, label="Persistance")


def sauvegarder_figure(fig, nom: str, dossier=FIGURES_DIR) -> Path:
    """Enregistre la figure en PNG dans reports/figures/ et retourne son chemin."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.png"
    fig.savefig(chemin, dpi=150, bbox_inches="tight", facecolor="white")
    return chemin


# ---------------------------------------------------------------------------
# 1. Validation : comparaison des modèles
# ---------------------------------------------------------------------------

def figure_validation(y_val, scores: dict, seuils: dict, persist):
    """
    Compare tous les modèles sur la validation.

    Paramètres
    ----------
    y_val : cibles réelles de la validation.
    scores : {nom du modèle: score continu sur la validation}.
    seuils : {nom du modèle: seuil de décision choisi sur la validation}.
    persist : prédictions de la persistance sur la validation.
    """
    fig, (ax_f1, ax_pr) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})

    # --- Gauche : F1 de chaque modèle, mesuré depuis la persistance ----------
    f1 = {nom: f1_score(y_val, scores[nom] >= seuils[nom]) for nom in scores}
    f1_ref = f1_score(y_val, persist)
    noms = sorted(f1, key=f1.get)          # meilleur modèle en haut
    positions = np.arange(len(noms))

    ax_f1.axvline(f1_ref, color=COULEUR_REFERENCE, linestyle="--", linewidth=1.5, zorder=1)
    # Fond blanc derrière l'étiquette pour qu'elle ne soit pas barrée par la ligne
    ax_f1.text(f1_ref, len(noms) - 0.4, f"Persistance\n{f1_ref:.4f}", ha="center", va="bottom",
               color=TEXTE_SECONDAIRE, fontsize=9,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    for y, nom in zip(positions, noms):
        ax_f1.plot([f1_ref, f1[nom]], [y, y], color=couleur(nom), linewidth=2, zorder=2)
        ax_f1.scatter(f1[nom], y, s=90, color=couleur(nom), edgecolor="white", linewidth=2, zorder=3)
        decalage = 0.004 if f1[nom] >= f1_ref else -0.004
        ax_f1.text(f1[nom] + decalage, y, f"{f1[nom]:.4f} ({f1[nom] - f1_ref:+.4f})",
                   va="center", ha="left" if decalage > 0 else "right", color=TEXTE, fontsize=9)

    ax_f1.set_yticks(positions, labels=noms)
    marge = 0.035
    ax_f1.set_xlim(min(min(f1.values()), f1_ref) - marge, max(max(f1.values()), f1_ref) + marge)
    ax_f1.set_ylim(-0.6, len(noms) + 0.3)
    ax_f1.set(xlabel="F1 (classe pénurie), seuil choisi sur la validation",
              title="F1 de chaque modèle par rapport à la persistance")
    _style(ax_f1, grille="x")

    # --- Droite : courbes précision–rappel ------------------------------------
    for rang, nom in enumerate(reversed(noms)):
        p, r, _ = precision_recall_curve(y_val, scores[nom])
        ax_pr.plot(r, p, color=couleur(nom, rang), linewidth=2,
                   label=f"{nom} (PR-AUC {average_precision_score(y_val, scores[nom]):.3f})")
    _point_persistance(ax_pr, y_val, persist)
    ax_pr.set(xlabel="Rappel", ylabel="Précision", xlim=(0.4, 1), ylim=(0.4, 1),
              title="Courbes précision–rappel (zoom)")
    ax_pr.legend(loc="lower left", fontsize=9, frameon=False)
    _style(ax_pr, grille="both")

    fig.suptitle("Validation : comparaison des modèles", fontsize=14, color=TEXTE, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Test : tableau de bord du champion
# ---------------------------------------------------------------------------

def figure_test(y_test, score, seuil, persist, heures, nom: str):
    """
    Tableau de bord du champion sur le test, comparé à la persistance.

    Paramètres
    ----------
    y_test : cibles réelles du test.
    score : score continu du champion sur le test.
    seuil : seuil de décision figé (choisi sur la validation).
    persist : prédictions de la persistance sur le test.
    heures : heure locale (0-23) de chaque relevé du test.
    nom : nom du champion.
    """
    y_test, score, persist, heures = map(np.asarray, (y_test, score, persist, heures))
    y_pred = (score >= seuil).astype(int)
    c_modele = couleur(nom)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    ax_met, ax_pr, ax_cm, ax_h = axes.ravel()

    # --- (a) Métriques : champion vs persistance ------------------------------
    metriques = {"F1": f1_score, "Précision": precision_score, "Rappel": recall_score}
    x = np.arange(len(metriques))
    largeur = 0.36
    for decalage, etiquette, pred, c in [(-largeur / 2, "Persistance", persist, COULEUR_REFERENCE),
                                         (largeur / 2, nom, y_pred, c_modele)]:
        valeurs = [f(y_test, pred) for f in metriques.values()]
        barres = ax_met.bar(x + decalage, valeurs, width=largeur - 0.03, color=c, label=etiquette)
        ax_met.bar_label(barres, fmt="%.3f", padding=3, color=TEXTE, fontsize=9)
    ax_met.set_xticks(x, labels=list(metriques))
    ax_met.set(ylim=(0, 1.08), ylabel="Valeur (classe pénurie)", title="Métriques sur le test")
    ax_met.legend(loc="upper center", ncols=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    _style(ax_met)

    # --- (b) Courbe précision–rappel, avec le seuil retenu ---------------------
    p, r, _ = precision_recall_curve(y_test, score)
    ax_pr.plot(r, p, color=c_modele, linewidth=2,
               label=f"{nom} (PR-AUC {average_precision_score(y_test, score):.3f})")
    ax_pr.scatter(recall_score(y_test, y_pred), precision_score(y_test, y_pred), s=90, color=c_modele,
                  edgecolor="white", linewidth=2, zorder=6, label=f"Seuil retenu ({seuil:.2f})")
    _point_persistance(ax_pr, y_test, persist)
    ax_pr.set(xlabel="Rappel", ylabel="Précision", xlim=(0.4, 1), ylim=(0.4, 1),
              title="Courbe précision–rappel (zoom)")
    ax_pr.legend(loc="lower left", fontsize=9, frameon=False)
    _style(ax_pr, grille="both")

    # --- (c) Matrice de confusion du champion --------------------------------
    cm = confusion_matrix(y_test, y_pred)
    # Couleur = part de la ligne : la diagonale (bonnes réponses) est foncée pour les deux
    # classes, même si les pénuries sont 7 fois moins nombreuses
    parts = cm / cm.sum(axis=1, keepdims=True)
    ax_cm.imshow(parts, cmap=DEGRADE_BLEU, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            part = parts[i, j]
            fonce = part > 0.5
            ax_cm.text(j, i, f"{cm[i, j]:,}".replace(",", " ") + f"\n{part:.1%} de la ligne",
                       ha="center", va="center", fontsize=11, color="white" if fonce else TEXTE)
    etiquettes = ["Pas de pénurie", "Pénurie"]
    ax_cm.set_xticks([0, 1], labels=etiquettes)
    ax_cm.set_yticks([0, 1], labels=etiquettes)
    ax_cm.set(xlabel="Prédiction", ylabel="Réalité à t + 30 min",
              title=f"Matrice de confusion — {nom} (couleur : part de la ligne)")
    for cote in ax_cm.spines.values():
        cote.set_visible(False)
    ax_cm.tick_params(length=0, labelcolor=TEXTE)
    ax_cm.title.set_color(TEXTE)

    # --- (d) F1 heure par heure ------------------------------------------------
    # Seules les heures avec au moins 50 pénuries sont gardées, sinon le F1 est trop instable
    toutes = np.arange(24)
    gardees = [h for h in toutes if y_test[heures == h].sum() >= 50]
    for etiquette, pred, c, style in [(nom, y_pred, c_modele, "-"), ("Persistance", persist, COULEUR_REFERENCE, "--")]:
        f1_h = [f1_score(y_test[heures == h], pred[heures == h]) for h in gardees]
        ax_h.plot(gardees, f1_h, style, color=c, linewidth=2, marker="o", markersize=6,
                  markeredgecolor="white")
        # Nom au bout de la courbe plutôt qu'une légende
        ax_h.annotate(etiquette, (gardees[-1], f1_h[-1]), xytext=(8, 0), textcoords="offset points",
                      va="center", color=TEXTE, fontsize=9)
    ax_h.set_xticks(range(0, 24, 2))
    ax_h.set_xlim(min(gardees) - 0.5, max(gardees) + 3)
    ax_h.set(xlabel="Heure (Europe/Paris)", ylabel="F1 (classe pénurie)",
             title="F1 heure par heure (heures avec ≥ 50 pénuries)")
    _style(ax_h)

    fig.suptitle(f"Test : {nom} contre la persistance", fontsize=14, color=TEXTE, fontweight="bold")
    fig.tight_layout()
    return fig
