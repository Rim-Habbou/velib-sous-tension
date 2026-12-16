"""
Affichage des tableaux de résultats dans le terminal (bibliothèque rich).

- afficher_resultats : tableau en couleur, meilleur modèle en vert, ✓ / ✗ par
  rapport à la persistance ;
- sauvegarder_resultats : le même tableau en CSV (pour Excel, pandas) et en
  texte (copie exacte de ce qui s'affiche dans le terminal).

Les tableaux d'entrée sont ceux produits par src.utils.metrics.tableau.
"""

import io
from pathlib import Path

import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table

REFERENCE = "Persistance"

# Colonnes affichées : (nom dans le DataFrame, titre dans le tableau)
COLONNES = [
    ("F1", "F1"),
    ("Précision", "Préc."),
    ("Rappel", "Rappel"),
    ("PR-AUC", "PR-AUC"),
    ("Rappel nouvelles pénuries", "Nouv."),
    ("Fins de pénurie détectées", "Fins"),
    ("seuil", "Seuil"),
]

# Légende affichée sous le tableau
LEGENDE = ("Δ pers. : écart de F1 avec la persistance · Préc. : précision\n"
           "Nouv. : part des nouvelles pénuries détectées · Fins : part des fins de pénurie bien prévues")


def _format(valeur) -> str:
    """Nombre à 3 décimales (4 dans le CSV), ou « – » pour une valeur manquante."""
    return "–" if pd.isna(valeur) else f"{valeur:.3f}"


def _ecart(valeur, reference) -> str:
    """Écart de F1 avec la persistance : ✓ en vert si positif, ✗ en rouge sinon."""
    ecart = valeur - reference
    if ecart > 0:
        return f"[green]✓ +{ecart:.3f}[/green]"
    return f"[red]✗ {ecart:.3f}[/red]"


def construire_tableau(resultats: pd.DataFrame, titre: str) -> Table:
    """
    Construit le tableau rich à partir d'un tableau de résultats trié par F1.

    - le meilleur modèle (hors persistance) est en gras vert ;
    - la colonne « Δ pers. » donne l'écart de F1 avec la référence.
    """
    reference = resultats.loc[REFERENCE, "F1"] if REFERENCE in resultats.index else None
    modeles = [nom for nom in resultats.index if nom != REFERENCE]
    meilleur = resultats.loc[modeles, "F1"].idxmax() if modeles else None

    table = Table(title=titre, caption=LEGENDE, box=box.ROUNDED, header_style="bold",
                  title_style="bold", caption_style="dim")
    # no_wrap : chaque valeur reste sur une seule ligne
    table.add_column("Modèle", no_wrap=True)
    colonnes = [(c, t) for c, t in COLONNES if c in resultats.columns]
    for i, (_, titre_colonne) in enumerate(colonnes):
        table.add_column(titre_colonne, justify="right", no_wrap=True)
        # La comparaison à la persistance se place juste après le F1
        if i == 0 and reference is not None:
            table.add_column("Δ pers.", justify="right", no_wrap=True)

    for nom, ligne in resultats.iterrows():
        cellules = [_format(ligne[c]) for c, _ in colonnes]
        if reference is not None:
            cellules.insert(1, "–" if nom == REFERENCE else _ecart(ligne["F1"], reference))

        if nom == meilleur:
            style = "bold green"
        elif nom == REFERENCE:
            style = "dim"
        else:
            style = None
        table.add_row(str(nom), *cellules, style=style)

    return table


def afficher_resultats(resultats: pd.DataFrame, titre: str, console: Console | None = None) -> Table:
    """Affiche le tableau dans le terminal et le retourne."""
    table = construire_tableau(resultats, titre)
    (console or Console()).print(table)
    return table


def sauvegarder_resultats(resultats: pd.DataFrame, titre: str, chemin_sans_extension) -> list[Path]:
    """
    Enregistre le tableau en CSV et en texte (même rendu que dans le terminal).

    Retourne la liste des fichiers créés.
    """
    base = Path(chemin_sans_extension)
    base.parent.mkdir(parents=True, exist_ok=True)

    csv = base.with_suffix(".csv")
    resultats.to_csv(csv, float_format="%.4f")   # valeurs manquantes = cases vides

    # Console « muette » : on récupère le rendu du tableau sans l'afficher une seconde fois
    console = Console(record=True, width=140, file=io.StringIO())
    console.print(construire_tableau(resultats, titre))
    txt = base.with_suffix(".txt")
    console.save_text(txt)

    return [csv, txt]
