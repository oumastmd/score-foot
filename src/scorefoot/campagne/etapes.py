"""Définition unique des étapes d'une campagne, en version complète et en version rapide.

Chaque étape est une commande lancée depuis la racine du dépôt, et la liste des fichiers de
résultats à rapporter. Le mode rapide (vérification en quelques minutes) réduit le volume :
1 extrait, quelques images, un seul détecteur et un seul tracker.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

EXTRAIT_RAPIDE = "117093:0"

BANC = [
    "yolo11m-4096 (référence, AGPL)",
    "rfdetr-medium-tuiles-1088-float16",
    "rfdetr-large-tuiles-1088-float16",
    "dfine-x-coco-tuiles-1088",
    "dfine-x-coco-tuiles-1088-entree-640",
    "dfine-x-coco-tuiles-640",
    "dfine-l-coco-tuiles-1088",
    "dfine-x-obj2coco-tuiles-1088",
    "rtdetrv2-r50-tuiles-1088",
]
DETECTEURS = ["yolo11m", "rfdetr-medium", "dfine-x-coco", "dfine-l-coco", "dfine-x-obj2coco", "rtdetrv2-r50"]
TRACKERS = ["supervision_bytetrack", "cbiou", "ocsort"]
ORDRE = ["tests", "donnees", "reference", "banc", "trackers", "qualite", "ballon"]
# Jeux publics à attacher au notebook Kaggle pour certaines étapes (référence complète propriétaire/jeu).
JEUX_KAGGLE = {"ballon": ["atomscott/teamtrack"]}


@dataclass(frozen=True)
class Etape:
    nom: str
    commande: list[str]
    resultats: list[str] = field(default_factory=list)  # chemins relatifs à la racine, fichiers ou dossiers
    gpu: bool = False  # étape lourde : à lancer de préférence sur Kaggle


def etapes(rapide: bool = False) -> dict[str, Etape]:
    py = sys.executable
    banc = ["--configurations", *BANC]
    if rapide:
        banc = ["--images-par-extrait", "3", "--configurations", BANC[0], BANC[1]]
    trackers = (["--detecteurs", "rfdetr-medium", "--trackers", "cbiou"] if rapide
                else ["--detecteurs", *DETECTEURS, "--trackers", *TRACKERS])  # fmt: skip
    qualite = ["--pas-images", "250"] if rapide else []
    ballon = ["--max-clips", "2", "--epoques", "1"] if rapide else ["--epoques", "10"]
    return {
        "tests": Etape("tests", [py, "-m", "pytest", "-q", "-p", "no:cacheprovider"]),
        "donnees": Etape("donnees", [py, "-c", "from scorefoot import donnees; raise SystemExit(donnees.executer())"]),
        "reference": Etape(
            "reference",
            [
                py,
                "-c",
                "from scorefoot import regression; from scorefoot.config import charger_config; "
                "raise SystemExit(regression.executer(charger_config(), regression.EXTRAITS, complet=True))",
            ],
            gpu=True,
        ),  # fmt: skip
        "banc": Etape(
            "banc", [py, "scripts/comparer_detecteurs.py", *banc], ["data/output/comparaison_detecteurs.json"], gpu=True
        ),  # fmt: skip
        "trackers": Etape(
            "trackers",
            [py, "scripts/comparer_trackers.py", *trackers],
            ["data/output/comparaison_trackers/resultats.json"],
            gpu=True,
        ),  # fmt: skip
        "qualite": Etape("qualite", [py, "scripts/qualite/controle_croise.py", *qualite], ["data/qualite"], gpu=True),
        "ballon": Etape(
            "ballon",
            [py, "-m", "scorefoot.ballon.entrainement", "--installer", "--sortie", "data/output/ballon", *ballon],
            ["data/output/ballon"],
            gpu=True,
        ),  # fmt: skip
    }


def selection(noms: list[str] | None, rapide: bool = False) -> list[Etape]:
    """Étapes demandées, dans l'ordre logique. Erreur claire si un nom est inconnu."""
    toutes = etapes(rapide)
    noms = noms or ORDRE
    inconnues = [n for n in noms if n not in toutes]
    if inconnues:
        raise ValueError("Étapes inconnues %s (choix : %s)" % (inconnues, ", ".join(ORDRE)))
    return [toutes[n] for n in ORDRE if n in noms]


def environnement(peripherique: str, rapide: bool) -> dict[str, str]:
    """Variables d'environnement communes aux deux lanceurs."""
    env = {"SCOREFOOT_PERIPHERIQUE": peripherique}
    if rapide:
        env["SCOREFOOT_EXTRAITS"] = EXTRAIT_RAPIDE
    return env
