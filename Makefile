# Vélib' sous tension : commandes du projet
#
# À lancer depuis la racine, avec l'environnement Python activé.
# Autre interpréteur possible : make train PYTHON=/chemin/vers/python

PYTHON ?= python
DATA   := data/raw/velib-2026-10-08.csv.gz
MODEL  ?= models/champion.joblib

.DEFAULT_GOAL := help
.PHONY: help install data train train-final predict clean

help:  ## Affiche la liste des commandes
	@grep -E '^[a-z-]+:.*## ' Makefile | awk -F ':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

install:  ## Installe les dépendances
	$(PYTHON) -m pip install -r requirements.txt

data: $(DATA)  ## Télécharge les données (si elles sont absentes)

train: $(DATA)  ## Entraîne les modèles et sauvegarde le champion
	$(PYTHON) -m src.models.train --sortie $(MODEL)

train-final: $(DATA)  ## Idem, champion ré-entraîné sur Train + Validation
	$(PYTHON) -m src.models.train --train-val --sortie $(MODEL)

predict: $(DATA) $(MODEL)  ## Évalue le champion sur le test (l'entraîne s'il est absent)
	$(PYTHON) -m src.models.predict --modele $(MODEL)

clean:  ## Supprime les fichiers temporaires de Python (ni données, ni modèle)
	find src notebooks -type d -name __pycache__ -prune -exec rm -rf {} +

# Fichiers créés seulement s'ils n'existent pas encore
$(DATA):
	$(PYTHON) src/data/download.py

$(MODEL): | $(DATA)
	$(PYTHON) -m src.models.train --sortie $(MODEL)
