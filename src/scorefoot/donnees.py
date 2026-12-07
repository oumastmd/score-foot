"""Téléchargement et vérification des fichiers de référence des tests.

La liste des fichiers et leurs empreintes SHA-256 sont dans tests/regression/donnees.json.
- Fichiers publics : téléchargement HTTP avec reprise après une coupure (en-tête Range).
- Fichiers à accès restreint (dépôt officiel atomscott/soccertrack-v2) : il faut avoir
  accepté les conditions sur Hugging Face et s'être connecté avec `.venv/bin/hf auth login`.
Un fichier déjà présent avec la bonne empreinte n'est pas retéléchargé.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from scorefoot.config import RACINE
from scorefoot.manifest import empreinte

log = logging.getLogger(__name__)

LISTE = RACINE / "tests/regression/donnees.json"
URL = "https://huggingface.co/datasets/{depot}/resolve/main/{fichier}"


def telecharger_public(url: str, chemin: Path, taille: int | None, essais: int = 40) -> None:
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
            log.warning("coupure (%s), reprise %d/%d dans 5 s", e, essai, essais)
            time.sleep(5)
    partiel.replace(chemin)


def telecharger_restreint(depot: str, fichier: str, chemin: Path) -> None:
    from huggingface_hub import hf_hub_download  # dépendance de développement

    source = hf_hub_download(depot, fichier, repo_type="dataset", local_dir=str(chemin.parent.parent.parent))
    if Path(source).resolve() != chemin.resolve():
        Path(source).replace(chemin)


def executer(verifier_seulement: bool = False, publics_seulement: bool = False) -> int:
    """Télécharge ce qui manque et vérifie tout. Renvoie le nombre d'erreurs.

    Sur Kaggle (SCOREFOOT_PUBLICS_SEULEMENT=1), on vérifie sans rien télécharger : les données sont en lecture seule.
    `publics_seulement` ignore les fichiers à accès restreint (notebook Kaggle de données, sans
    compte Hugging Face) : ils sont fournis à part.
    """
    if os.environ.get("SCOREFOOT_PUBLICS_SEULEMENT") == "1":  # Kaggle : données montées en lecture seule
        publics_seulement = verifier_seulement = True
    erreurs = 0
    for d in json.load(open(LISTE))["fichiers"]:
        if publics_seulement and d["acces"] != "public":
            continue
        chemin = RACINE / d["chemin"]
        if chemin.exists() and empreinte(chemin) == d["sha256"]:
            print("ok        %s" % d["chemin"])
            continue
        if verifier_seulement:
            print(("MANQUANT  %s" if not chemin.exists() else "DIFFÉRENT %s") % d["chemin"])
            erreurs += 1
            continue
        print("télécharge %s" % d["chemin"], flush=True)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        if d["acces"] == "public":
            telecharger_public(URL.format(depot=d["depot"], fichier=d["fichier_depot"]), chemin, d.get("taille"))
        else:
            telecharger_restreint(d["depot"], d["fichier_depot"], chemin)
        if empreinte(chemin) != d["sha256"]:
            print("ERREUR    empreinte différente : %s" % d["chemin"])
            erreurs += 1
        else:
            print("ok        %s" % d["chemin"])
    return erreurs
