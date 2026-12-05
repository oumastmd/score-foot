"""Exécuteur commun : lance des étapes et range leurs résultats. Même code en local et sur Kaggle.

    python -m scorefoot.campagne.executeur --racine DÉPÔT --sortie DOSSIER --etapes banc trackers [--rapide]

Chaque étape écrit log_<étape>.txt ; ses fichiers de résultats sont copiés dans la sortie dès
qu'elle se termine, et journal.json est mis à jour : si l'exécution s'arrête en route, les
étapes finies sont conservées. Une étape en échec n'empêche pas les suivantes.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from scorefoot.campagne.etapes import selection


def copier(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    elif source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, destination)


def executer(racine: Path, sortie: Path, noms: list[str] | None, rapide: bool) -> dict:
    sortie.mkdir(parents=True, exist_ok=True)
    (racine / "models").mkdir(exist_ok=True)
    journal_chemin = sortie / "journal.json"
    journal = {
        "debut": datetime.now().isoformat(timespec="seconds"),
        "machine": platform.node() or "inconnue",
        "peripherique": os.environ.get("SCOREFOOT_PERIPHERIQUE", "réglage par défaut"),
        "rapide": rapide,
        "etapes": {},
    }
    for etape in selection(noms, rapide):
        print("\n===== %s =====" % etape.nom, flush=True)
        t0 = time.time()
        log = sortie / ("log_%s.txt" % etape.nom)
        with open(log, "w") as f:
            r = subprocess.run(etape.commande, cwd=racine, stdout=f, stderr=subprocess.STDOUT, text=True)
        for chemin in etape.resultats:
            copier(racine / chemin, sortie / Path(chemin).name)
        journal["etapes"][etape.nom] = {"code_retour": r.returncode, "duree_min": round((time.time() - t0) / 60, 1)}
        json.dump(journal, open(journal_chemin, "w"), indent=2, ensure_ascii=False)
        etat = "ok" if r.returncode == 0 else "ÉCHEC (code %d)" % r.returncode
        print("%s : %s en %.1f min" % (etape.nom, etat, journal["etapes"][etape.nom]["duree_min"]), flush=True)
        print("".join(open(log).readlines()[-12:]), flush=True)
    journal["fin"] = datetime.now().isoformat(timespec="seconds")
    json.dump(journal, open(journal_chemin, "w"), indent=2, ensure_ascii=False)
    return journal


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--racine", required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--etapes", nargs="*")
    a.add_argument("--rapide", action="store_true")
    args = a.parse_args()
    journal = executer(Path(args.racine), Path(args.sortie), args.etapes, args.rapide)
    echecs = [n for n, e in journal["etapes"].items() if e["code_retour"] != 0]
    raise SystemExit(1 if echecs else 0)


if __name__ == "__main__":
    main()
