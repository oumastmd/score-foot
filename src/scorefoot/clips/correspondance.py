"""A3 : correction manuelle simple des identifiants (fusions de pistes, noms des joueurs).

Fichier JSON : {"fusions": [[3, 17], [5, 9, 12]], "noms": {"3": "Ali", "5": "Karim"}}
- chaque liste de `fusions` regroupe des identifiants qui sont le même joueur ; le plus petit identifiant du
  groupe devient l'identifiant du joueur ;
- `noms` donne un nom à un identifiant (celui du groupe) pour nommer les fichiers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


def lire(chemin) -> dict:
    d = json.load(open(chemin))
    inconnus = set(d) - {"fusions", "noms"}
    if inconnus:
        raise ValueError("Clés inconnues dans %s : %s" % (chemin, ", ".join(sorted(inconnus))))
    return {"fusions": d.get("fusions", []), "noms": {int(k): str(v) for k, v in d.get("noms", {}).items()}}


def table_fusions(fusions: list[list[int]]) -> dict[int, int]:
    """Identifiant → identifiant du groupe (le plus petit), en suivant les groupes qui se recouvrent."""
    parent: dict[int, int] = {}

    def racine(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for groupe in fusions:
        if len(groupe) < 2:
            raise ValueError("Une fusion demande au moins deux identifiants : %s" % groupe)
        for a in groupe[1:]:
            ra, rb = racine(groupe[0]), racine(a)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {x: racine(x) for x in list(parent)}


def appliquer(actions: pd.DataFrame, correspondance: dict) -> pd.DataFrame:
    """Remplace les identifiants fusionnés dans la colonne `joueur`."""
    table = table_fusions(correspondance["fusions"])
    return actions.assign(joueur=actions.joueur.map(lambda x: table.get(int(x), int(x))))


def nom_fichier(joueur: int, noms: dict[int, str]) -> str:
    """`joueur_07` ou `joueur_07_Ali` ; seuls lettres, chiffres, tiret et souligné sont gardés dans le nom."""
    nom = re.sub(r"[^\w-]+", "_", noms.get(int(joueur), ""), flags=re.UNICODE).strip("_")
    return "joueur_%02d%s" % (int(joueur), "_" + nom if nom else "")


def ecrire_exemple(chemin) -> None:
    Path(chemin).write_text(json.dumps({"fusions": [[3, 17]], "noms": {"3": "Ali"}}, indent=2, ensure_ascii=False))
