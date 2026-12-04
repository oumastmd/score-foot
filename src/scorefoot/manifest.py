"""Traçabilité : chaque étape écrit ce qui l'a produite (code, réglages, versions, entrées, durée)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

from scorefoot.config import RACINE

BIBLIOTHEQUES = ["numpy", "pandas", "scipy", "opencv-python", "supervision", "pyarrow", "torch", "ultralytics"]


def version_du_code() -> dict:
    def git(*args):
        r = subprocess.run(["git", *args], cwd=RACINE, capture_output=True, text=True)
        return r.stdout.strip()

    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "modifications_non_commitees": bool(git("status", "--porcelain")),
    }


def versions_bibliotheques() -> dict:
    versions = {}
    for nom in BIBLIOTHEQUES:
        try:
            versions[nom] = metadata.version(nom)
        except metadata.PackageNotFoundError:
            pass
    return versions


def empreinte(chemin, taille_bloc: int = 1 << 20) -> str:
    """SHA-256 d'un fichier."""
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(taille_bloc), b""):
            h.update(bloc)
    return h.hexdigest()


def ecrire_manifest(dossier, etape: str, reglages: dict, entrees: dict, duree_s: float) -> None:
    """Ajoute l'entrée de `etape` dans `<dossier>/manifest.json` (une entrée par étape, la dernière exécution)."""
    chemin = Path(dossier) / "manifest.json"
    contenu = json.load(open(chemin)) if chemin.exists() else {}
    contenu[etape] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "code": version_du_code(),
        "python": platform.python_version(),
        "bibliotheques": versions_bibliotheques(),
        "reglages": reglages,
        "entrees": entrees,
        "duree_s": round(duree_s, 1),
    }
    json.dump(contenu, open(chemin, "w"), indent=2, ensure_ascii=False)
