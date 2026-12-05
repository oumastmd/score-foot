"""Test de non-régression vidéo sur les extraits de référence.

Pour chaque extrait : suivi (à partir du cache des détections), équipes, correction,
puis comparaison de 8 mesures à `tests/regression/reference.json`. Une mesure qui se
dégrade au-delà de sa tolérance sur un seul extrait fait échouer le test.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from scorefoot.config import RACINE, Config
from scorefoot.etapes import correction, equipes, suivi
from scorefoot.etapes.suivi import fichier_cache

log = logging.getLogger(__name__)

REFERENCE = RACINE / "tests/regression/reference.json"
GT = RACINE / "data/raw/soccertrack_v2/annotations/boxes.parquet"
EXTRAITS_REFERENCE = ["117093:0", "117093:120", "118575:0", "128057:0", "132877:0"]
# SCOREFOOT_EXTRAITS (par exemple "117093:0") limite les extraits traités : mode rapide des campagnes.
EXTRAITS = os.environ["SCOREFOOT_EXTRAITS"].split(",") if os.environ.get("SCOREFOOT_EXTRAITS") else EXTRAITS_REFERENCE
DUREE_S = 30.0

# Mesures contrôlées : sens (+1 : plus haut = mieux, -1 : plus bas = mieux) et tolérance.
MESURES = {
    "detection_rappel": (+1, 0.002),
    "suivi_brut_IDF1": (+1, 0.002),
    "effectifs_ecart": (-1, 0),
    "corrige_IDR": (+1, 0.002),
    "corrige_IDF1": (+1, 0.002),
    "corrige_changements": (-1, 0),
    "corrige_personnes_en_trop": (-1, 0.01),
    "corrige_identifiants_par_joueur": (-1, 0.01),
}
INFOS = ["effectifs", "coupes", "recollages", "trajectoires_corrigees"]


@dataclass(frozen=True)
class Extrait:
    sequence: str
    debut_s: float

    @classmethod
    def depuis_texte(cls, texte: str) -> Extrait:
        sequence, debut = texte.split(":")
        return cls(sequence, float(debut))

    @property
    def nom(self) -> str:
        return "%s:%g" % (self.sequence, self.debut_s)

    @property
    def video(self) -> Path:
        return RACINE / ("data/raw/soccertrack_v2/videos/%s.mp4" % self.sequence)

    @property
    def points_cles(self) -> Path:
        return RACINE / f"data/raw/soccertrack_v2_officiel/raw/{self.sequence}/{self.sequence}_keypoints.json"

    @property
    def dossier(self) -> Path:
        return RACINE / ("data/output/validation/%s_t%g" % (self.sequence, self.debut_s))


def lancer_pipeline(x: Extrait, cfg: Config, complet: bool = False, sans_video: bool = True) -> None:
    """Suivi, équipes et correction sur un extrait, avec évaluation par rapport aux annotations."""
    suivi.lancer(
        x.video,
        x.points_cles,
        x.dossier,
        cfg,
        x.debut_s,
        DUREE_S,
        gt=GT,
        sequence=x.sequence,
        recalculer=complet,
        sans_video=sans_video,
    )
    equipes.lancer(x.video, x.dossier, cfg, sans_video=sans_video)
    correction.lancer(x.video, x.dossier, cfg, gt=GT, sequence=x.sequence, sans_video=sans_video)


def mesurer(x: Extrait) -> dict:
    """Mesures d'un extrait, lues dans les résumés des trois étapes."""
    return mesurer_dossier(x.dossier)


def mesurer_dossier(dossier: Path) -> dict:
    """Mesures lues dans les résumés des trois étapes d'un dossier de sortie."""
    s = json.load(open(dossier / "resume.json"))
    e = json.load(open(dossier / "resume_equipes.json"))
    c = json.load(open(dossier / "resume_correction.json"))
    brut, fin = c["evaluation"]["1_suivi_brut"], c["evaluation"]["4_decoupe_et_recollage"]
    p = e["presents_par_image_mediane"]
    effectifs = {
        "A": [p.get("A/joueur", 0), p.get("A/gardien", 0)],
        "B": [p.get("B/joueur", 0), p.get("B/gardien", 0)],
        "arbitres": p.get("arbitre/arbitre", 0),
    }
    ecart = (
        abs(effectifs["A"][0] - 10)
        + abs(effectifs["A"][1] - 1)
        + abs(effectifs["B"][0] - 10)
        + abs(effectifs["B"][1] - 1)
        + abs(effectifs["arbitres"] - 1)
    )
    return {
        "detection_rappel": round(s["evaluation_apres_filtre"]["rappel_detection"], 4),
        "suivi_brut_IDF1": round(brut["IDF1_toutes_personnes"], 4),
        "effectifs_ecart": ecart,
        "corrige_IDR": round(fin["rappel_identite_IDR"], 4),
        "corrige_IDF1": round(fin["IDF1_toutes_personnes"], 4),
        "corrige_changements": fin["changements_identifiant"],
        "corrige_personnes_en_trop": round(fin["personnes_en_trop_par_image"], 4),
        "corrige_identifiants_par_joueur": round(fin["identifiants_par_joueur_moyenne"], 4),
        "effectifs": effectifs,
        "coupes": len(c["coupes"]),
        "recollages": len(c["recollages"]),
        "trajectoires_corrigees": c["trajectoires_apres"],
    }


def comparer(reference: dict, resultats: dict) -> tuple[list, list, list[str]]:
    """Compare les mesures à la référence. Renvoie (dégradations, améliorations, lignes de rapport)."""
    degradations, ameliorations, rapport = [], [], []
    for x, m in resultats.items():
        rapport.append("== %s" % x)
        if x not in reference:
            rapport.append("  absent de la référence")
            continue
        for k, (sens, tol) in MESURES.items():
            avant, apres = reference[x][k], m[k]
            delta = (apres - avant) * sens
            etat = "=" if delta == 0 else ("mieux" if delta > 0 else ("PIRE" if -delta > tol else "≈ (tolérance)"))
            if etat == "PIRE":
                degradations.append((x, k, avant, apres))
            elif etat == "mieux":
                ameliorations.append((x, k, avant, apres))
            rapport.append("  %-34s %10s → %-10s %s" % (k, avant, apres, etat))
        for k in INFOS:
            if reference[x].get(k) != m[k]:
                rapport.append("  (info) %-27s %s → %s" % (k, reference[x].get(k), m[k]))
    return degradations, ameliorations, rapport


def commit_courant() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + (" (modifications non commitées)" if dirty else "")


def executer(cfg: Config, extraits: list[str] | None = None, complet: bool = False, mettre_a_jour: bool = False) -> int:
    """Lance la non-régression. Renvoie le code de sortie : 0 si aucune régression, 1 sinon."""
    resultats = {}
    for texte in extraits or EXTRAITS:
        x = Extrait.depuis_texte(texte)
        if not complet and not fichier_cache(cfg, x.dossier).exists():
            raise SystemExit("Pas de cache de détections pour %s : lancer avec --complet." % x.nom)
        print("== %s" % x.nom, flush=True)
        lancer_pipeline(x, cfg, complet)
        resultats[x.nom] = mesurer(x)

    if mettre_a_jour:
        json.dump(
            {
                "date": date.today().isoformat(),
                "commit": commit_courant(),
                "tolerances": {
                    k: {"sens": "plus haut = mieux" if s > 0 else "plus bas = mieux", "tolerance": t}
                    for k, (s, t) in MESURES.items()
                },
                "extraits": resultats,
            },
            open(REFERENCE, "w"),
            indent=2,
            ensure_ascii=False,
        )
        print("Référence enregistrée dans %s" % REFERENCE.relative_to(RACINE))
        return 0

    if not REFERENCE.exists():
        raise SystemExit("Pas de référence : lancer avec --mettre-a-jour.")
    degradations, ameliorations, rapport = comparer(json.load(open(REFERENCE))["extraits"], resultats)
    print("\n".join(rapport) + "\n")
    if degradations:
        print("❌ RÉGRESSION sur %d mesure(s) :" % len(degradations))
        for x, k, avant, apres in degradations:
            print("   %s  %s : %s → %s" % (x, k, avant, apres))
        return 1
    if ameliorations:
        print(
            "✅ Aucune régression. %d mesure(s) améliorée(s) : mettre à jour la référence avec --mettre-a-jour "
            "dans le même commit, en expliquant pourquoi." % len(ameliorations)
        )
    else:
        print("✅ Aucune régression : mesures identiques à la référence.")
    return 0
