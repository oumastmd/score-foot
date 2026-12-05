"""Lanceur local : l'exécuteur commun, sur cette machine (GPU du Mac par défaut)."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from scorefoot.campagne.etapes import environnement
from scorefoot.config import RACINE

DOSSIER = RACINE / "data/campagnes"


def identifiant(ou: str, rapide: bool) -> str:
    return "%s-%s%s" % (datetime.now().strftime("%Y%m%d-%H%M"), ou, "-rapide" if rapide else "")


def lancer(noms: list[str] | None, rapide: bool, peripherique: str = "mps") -> Path:
    sortie = DOSSIER / identifiant("local", rapide)
    env = {**os.environ, **environnement(peripherique, rapide), "PYTHONPATH": str(RACINE / "src")}
    commande = [sys.executable, "-m", "scorefoot.campagne.executeur", "--racine", str(RACINE), "--sortie", str(sortie)]
    commande += ["--etapes", *noms] if noms else []
    commande += ["--rapide"] if rapide else []
    r = subprocess.run(commande, cwd=RACINE, env=env)
    print("Résultats : %s (code %d)" % (sortie.relative_to(RACINE), r.returncode))
    return sortie
