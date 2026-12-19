"""
Figures propres au rapport (reports/rapport.tex), enregistrées dans reports/figures/.

- donnees.png : taux de pénurie par heure (semaine / week-end) et par station ;
- arbre_profondeur.png, importance_variables.png : figures déjà calculées dans
  le notebook 03, extraites telles quelles de ses sorties.

Les figures de résultats (validation, test), dans le même dossier, sont
créées par `make train` et `make predict`.

Utilisation, depuis la racine du projet :
    python reports/generer_figures.py
"""

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # pas de fenêtre : on enregistre seulement
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import filter_and_split, load_and_clean          # noqa: E402
from src.features import build_features                        # noqa: E402
from src.models.train import DATA_PATH                         # noqa: E402
from src.utils.figures import (COULEUR_REFERENCE, PALETTE, TEXTE,  # noqa: E402
                               TEXTE_SECONDAIRE, _style)

DOSSIER = ROOT / "reports" / "figures"
NOTEBOOK_03 = ROOT / "notebooks" / "03_arbres_boosting_kppv.ipynb"


# ---------------------------------------------------------------------------
# 1. Description des données
# ---------------------------------------------------------------------------

def figure_donnees(chemin):
    """Taux de pénurie à t + 30 min selon l'heure, et répartition entre les stations."""
    train_df, val_df, test_df = filter_and_split(build_features(load_and_clean(DATA_PATH)))
    df = pd.concat([train_df, val_df, test_df])

    fig, (ax_h, ax_s) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})

    # Gauche : taux de pénurie par heure, jours ouvrés vs week-end
    heure = df["collected_at_paris"].dt.hour
    for weekend, nom, couleur, style in [(0, "Jours ouvrés", PALETTE[0], "-"),
                                         (1, "Week-end", PALETTE[1], "--")]:
        taux = df[df["is_weekend"] == weekend].groupby(heure)["cible"].mean() * 100
        ax_h.plot(taux.index, taux.values, style, color=couleur, linewidth=2, marker="o",
                  markersize=5, markeredgecolor="white", label=nom)
    # Les deux courbes se rejoignent à 23 h : une légende plutôt que des étiquettes en bout de ligne
    ax_h.legend(loc="upper left", frameon=False, labelcolor=TEXTE)
    ax_h.set_xticks(range(0, 24, 2))
    ax_h.set_xlim(-0.5, 23.5)
    ax_h.set(xlabel="Heure (Europe/Paris)", ylabel="Taux de pénurie (%)",
             title="Taux de pénurie à t + 30 min selon l'heure")
    _style(ax_h)

    # Droite : taux de pénurie de chaque station (80 stations)
    taux_station = df.groupby("station_code")["cible"].mean() * 100
    ax_s.hist(taux_station, bins=np.arange(0, 50, 2.5), color=PALETTE[0], edgecolor="white", linewidth=2)
    moyenne = df["cible"].mean() * 100
    ax_s.axvline(moyenne, color=COULEUR_REFERENCE, linestyle="--", linewidth=1.5)
    ax_s.text(moyenne + 0.8, ax_s.get_ylim()[1] * 0.92, f"moyenne {moyenne:.1f} %",
              color=TEXTE_SECONDAIRE, fontsize=9)
    ax_s.set(xlabel="Taux de pénurie de la station (%)", ylabel="Nombre de stations",
             title="Répartition des 80 stations")
    _style(ax_s)

    fig.tight_layout()
    fig.savefig(chemin, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Figures du notebook 03
# ---------------------------------------------------------------------------

def extraire_figure_notebook(notebook, marqueur, chemin):
    """Enregistre la première image produite par la cellule dont le code contient `marqueur`."""
    cellules = json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
    for cellule in cellules:
        if cellule["cell_type"] == "code" and marqueur in "".join(cellule["source"]):
            for sortie in cellule.get("outputs", []):
                if "image/png" in sortie.get("data", {}):
                    Path(chemin).write_bytes(base64.b64decode(sortie["data"]["image/png"]))
                    return
    raise ValueError(f"Aucune image trouvée pour « {marqueur} » : relancer le notebook 03.")


def main():
    DOSSIER.mkdir(parents=True, exist_ok=True)
    figure_donnees(DOSSIER / "donnees.png")
    extraire_figure_notebook(NOTEBOOK_03, "complexité vs performance", DOSSIER / "arbre_profondeur.png")
    extraire_figure_notebook(NOTEBOOK_03, "permutation_importance", DOSSIER / "importance_variables.png")
    print(f"Figures enregistrées dans {DOSSIER}")


if __name__ == "__main__":
    main()
