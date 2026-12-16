"""
Téléchargement des données Vélib' et vérification de leur empreinte MD5.

Utilisation, depuis la racine du projet :
    python src/data/download.py
"""

import hashlib
import os
import sys
import urllib.request

URL = "https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz"
EXPECTED_MD5 = "02ab1e3fdac10579e4ce93d1540a5dc7"
OUTPUT_DIR = "data/raw"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "velib-2026-10-08.csv.gz")


def check_md5(file_path):
    """Calcule l'empreinte MD5 d'un fichier, lu par blocs."""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def main():
    # Inutile de retélécharger un fichier déjà présent et correct
    if os.path.exists(OUTPUT_PATH) and check_md5(OUTPUT_PATH) == EXPECTED_MD5:
        print(f"Données déjà présentes et correctes : {OUTPUT_PATH}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Fichier temporaire : un téléchargement incomplet ne remplace jamais les données
    temp_path = OUTPUT_PATH + ".part"
    print(f"Téléchargement depuis {URL}...")
    urllib.request.urlretrieve(URL, temp_path)

    print("Vérification de l'empreinte MD5...")
    actual_md5 = check_md5(temp_path)

    if actual_md5 != EXPECTED_MD5:
        os.remove(temp_path)
        # sys.exit avec un message : code de sortie 1, donc `make` s'arrête aussi
        sys.exit(f"Erreur : MD5 attendu {EXPECTED_MD5}, obtenu {actual_md5}")

    os.replace(temp_path, OUTPUT_PATH)
    print("Succès : L'empreinte MD5 est correcte.")


if __name__ == "__main__":
    main()
