"""Télécharge les fichiers de référence des tests de non-régression et vérifie leur empreinte.

La liste des fichiers et leurs empreintes SHA-256 sont dans tests/regression/donnees.json.
- Fichiers publics : téléchargement HTTP avec reprise après une coupure (en-tête Range).
- Fichiers à accès restreint (dépôt officiel atomscott/soccertrack-v2) : il faut avoir
  accepté les conditions sur Hugging Face et s'être connecté avec `.venv/bin/hf auth login`.
Un fichier déjà présent avec la bonne empreinte n'est pas retéléchargé.

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/telecharger_donnees.py            # télécharge ce qui manque
    .venv/bin/python -I scripts/telecharger_donnees.py --verifier # vérifie seulement
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
LISTE = RACINE / "tests/regression/donnees.json"
URL = "https://huggingface.co/datasets/{depot}/resolve/main/{fichier}"


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def telecharger_public(url, chemin, taille, essais=40):
    """Téléchargement HTTP avec reprise : en cas de coupure, on repart de la taille déjà reçue."""
    partiel = chemin.with_suffix(chemin.suffix + ".partiel")
    for essai in range(1, essais + 1):
        deja = partiel.stat().st_size if partiel.exists() else 0
        if taille and deja >= taille:
            break
        requete = urllib.request.Request(url, headers={"Range": "bytes=%d-" % deja} if deja else {})
        try:
            with urllib.request.urlopen(requete, timeout=60) as r, open(partiel, "ab" if deja else "wb") as f:
                if deja and r.status != 206:  # le serveur ignore la reprise : on recommence
                    f.seek(0)
                    f.truncate()
                while True:
                    bloc = r.read(1 << 20)
                    if not bloc:
                        break
                    f.write(bloc)
            if not taille or partiel.stat().st_size >= taille:
                break
        except (urllib.error.URLError, OSError) as e:
            print("    coupure (%s), reprise %d/%d dans 5 s" % (e, essai, essais), flush=True)
            time.sleep(5)
    partiel.replace(chemin)


def telecharger_restreint(depot, fichier, chemin):
    from huggingface_hub import hf_hub_download
    source = hf_hub_download(depot, fichier, repo_type="dataset", local_dir=str(chemin.parent.parent.parent))
    if Path(source).resolve() != chemin.resolve():
        Path(source).replace(chemin)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--verifier", action="store_true", help="vérifie les empreintes sans rien télécharger")
    args = a.parse_args()

    erreurs = 0
    for d in json.load(open(LISTE))["fichiers"]:
        chemin = RACINE / d["chemin"]
        if chemin.exists() and sha256(chemin) == d["sha256"]:
            print("ok        %s" % d["chemin"])
            continue
        if args.verifier:
            print("MANQUANT  %s" % d["chemin"] if not chemin.exists() else "DIFFÉRENT %s" % d["chemin"])
            erreurs += 1
            continue
        print("télécharge %s" % d["chemin"], flush=True)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        if d["acces"] == "public":
            telecharger_public(URL.format(depot=d["depot"], fichier=d["fichier_depot"]), chemin, d.get("taille"))
        else:
            telecharger_restreint(d["depot"], d["fichier_depot"], chemin)
        if sha256(chemin) != d["sha256"]:
            print("ERREUR    empreinte différente : %s" % d["chemin"])
            erreurs += 1
        else:
            print("ok        %s" % d["chemin"])
    sys.exit(1 if erreurs else 0)


if __name__ == "__main__":
    main()
