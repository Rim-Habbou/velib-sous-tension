# Vélib' sous tension : Prévoir les stations en difficulté

Ce dépôt contient le code de préparation, d'analyse et de modélisation pour le projet "Vélib' sous tension". 

## Définition de la cible (Question A : Départ impossible)
L'objectif est d'anticiper l'état futur des 80 stations étudiées. La cible exacte est définie ainsi : **la station disposera-t-elle de moins de deux vélos (mécaniques ou électriques) disponibles à un horizon de 30 (ou 60) minutes ?**

> Le code et les résultats actuels portent sur l'horizon **30 minutes**. L'horizon 60 minutes n'est pas encore implémenté.

## Installation
Projet testé avec **Python 3.12**. Depuis la racine du dépôt :
```bash
python3.12 -m venv .venv
source .venv/bin/activate
make install
```

## Utilisation
`make` affiche la liste des commandes. L'environnement Python doit être activé.

| Commande | Effet |
|---|---|
| `make data` | Télécharge les données si elles sont absentes |
| `make train` | Entraîne les modèles et sauvegarde le champion dans `models/champion.joblib` |
| `make train-final` | Idem, avec le champion ré-entraîné sur Train + Validation |
| `make predict` | Évalue le modèle sauvegardé sur le test (l'entraîne d'abord s'il est absent) |
| `make clean` | Supprime les fichiers temporaires de Python |

`make train` et `make train-final` écrivent dans le même fichier : le dernier lancé remplace l'autre.

### Sorties
Les résultats s'affichent sous forme de tableau dans le terminal, et `make predict` ouvre une fenêtre de graphiques (fermer la fenêtre pour terminer). Tout est enregistré dans `reports/figures/` :

| Fichier | Créé par | Contenu |
|---|---|---|
| `validation_resultats.csv` / `.txt` | `make train` | métriques de chaque modèle sur la validation |
| `validation_modeles.png` | `make train` | F1 de chaque modèle par rapport à la persistance, courbes précision–rappel |
| `test_resultats.csv` / `.txt` | `make predict` | métriques du champion et de la persistance sur le test |
| `test_champion.png` | `make predict` | métriques, courbe précision–rappel, matrice de confusion, F1 par heure |

Pour enregistrer les graphiques sans ouvrir de fenêtre : `python -m src.models.predict --sans-fenetre`.

Les notebooks se lancent avec `jupyter lab`, après `make data` :

| Notebook | Contenu |
|---|---|
| `01_exploration_et_baseline` | Exploration, cible, découpage, baseline de persistance |
| `02_feature_engineering_et_modelisation` | Variables explicatives, Bayes naïf, première forêt aléatoire |
| `03_arbres_boosting_kppv` | Réglage et comparaison des arbres, du boosting et du k-PPV, évaluation sur le test |

## Méthode
- **Variables :** état de la station à l'instant t, évolution sur 15, 30 et 60 minutes, taux de remplissage, heure et jour. Aucune information postérieure à t.
- **Découpage chronologique**, avec 30 minutes d'écart entre les blocs pour éviter les fuites :

  | Bloc | Période (2026) | Relevés | Taux de pénurie |
  |---|---|---|---|
  | Train | 25 août – 25 septembre | 227 420 | 10,57 % |
  | Validation | 26 septembre – 1er octobre | 45 230 | 12,99 % |
  | Test | 2 – 8 octobre | 52 220 | 12,32 % |

- **Choix des modèles :** hyperparamètres et seuils de décision choisis sur la validation, puis figés pour le test.
- **Métrique principale :** F1-score sur la classe « pénurie », car les classes sont déséquilibrées.
- **Référence à battre :** la persistance, qui suppose que l'état de la station ne change pas en 30 minutes.

## Résultats sur le test (horizon 30 minutes)

| Modèle | F1 | Écart avec la persistance | PR-AUC |
|---|---|---|---|
| **HistGradientBoosting réglé** | **0,7577** | **+0,0231** | **0,8344** |
| Forêt aléatoire | 0,7526 | +0,0180 | 0,8276 |
| Arbre de décision | 0,7476 | +0,0130 | 0,8081 |
| Persistance | 0,7346 | – | – |
| k plus proches voisins | 0,7204 | −0,0142 | 0,7834 |

Le modèle retenu détecte 27 % des nouvelles pénuries (station approvisionnée à t, en pénurie 30 minutes plus tard), que la persistance ne peut pas voir. Ces résultats portent sur une seule semaine de test.

## Organisation du dépôt
```text
├── Makefile                  commandes du projet
├── requirements.txt          dépendances
├── data/raw/                 données brutes (non versionnées)
├── models/                   modèle entraîné (non versionné)
├── notebooks/                exploration et comparaison des modèles
├── reports/figures/          tableaux et graphiques produits par make train / make predict
└── src/
    ├── data/
    │   ├── download.py       téléchargement et vérification MD5
    │   ├── preprocessing.py  lecture et nettoyage
    │   └── dataset.py        cible et découpage Train / Validation / Test
    ├── features/
    │   └── build_features.py variables explicatives
    ├── models/
    │   ├── baselines.py      persistance et taux historique
    │   ├── train.py          entraînement et choix du champion
    │   └── predict.py        prédiction et évaluation sur le test
    └── utils/
        ├── metrics.py        métriques et choix du seuil
        ├── affichage.py      tableaux dans le terminal
        └── figures.py        graphiques
```

## Données et attribution
Le jeu de données provient d'une collecte régulière du flux de disponibilité en temps réel de **Vélib' Métropole** mis à disposition par **Paris Data**.
- **Licence :** Open Database License (ODbL).
- **Période collectée :** Du 25 août au 8 octobre 2026.

Conformément aux consignes, le fichier compressé figé n'est pas versionné dans ce dépôt. 
- **URL de téléchargement :** `https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz`
- **Empreinte MD5 :** `02ab1e3fdac10579e4ce93d1540a5dc7`

### Procédure de récupération
Pour télécharger les données dans le répertoire `data/raw/` et vérifier automatiquement l'empreinte MD5, exécutez `make data`, ou directement :
```bash
python src/data/download.py
```

## Licence
Le code est distribué sous licence **MIT** (voir [LICENSE](LICENSE)). Les données restent soumises à la licence **ODbL** de Vélib' Métropole / Paris Data.
