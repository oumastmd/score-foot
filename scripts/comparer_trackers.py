"""Recherche : compare les trackers avec chaque détecteur sur les extraits de référence.

Pour chaque (détecteur, tracker, extrait) : suivi à partir des détections en cache du dossier
de validation, puis équipes et correction, dans data/output/comparaison_trackers/ (les sorties
de référence ne sont pas touchées). Mesures : les mêmes que la non-régression.

Usage (depuis la racine du dépôt, après `scorefoot regression --complet` pour chaque détecteur) :
    .venv/bin/python -I scripts/comparer_trackers.py [--trackers bytetrack ocsort] [--detecteurs yolo11m]
Résultats : data/output/comparaison_trackers/resultats.json
"""

import argparse
import json
import logging
import time

from scorefoot.config import RACINE, charger_config
from scorefoot.etapes import correction, equipes, suivi
from scorefoot.etapes.suivi import fichier_cache
from scorefoot.regression import DUREE_S, EXTRAITS, GT, Extrait, mesurer_dossier
from scorefoot.suivi.en_ligne import TRACKERS

DETECTEURS = {
    "yolo11m": {"moteur": "ultralytics"},
    "rfdetr-medium": {"moteur": "rfdetr", "rfdetr_tuile_px": 1088, "rfdetr_demi_precision": True},
    "dfine-x-coco": {"moteur": "transformers", "hf_modele": "ustc-community/dfine-xlarge-coco"},
    "dfine-l-coco": {"moteur": "transformers", "hf_modele": "ustc-community/dfine-large-coco"},
    "dfine-x-obj2coco": {"moteur": "transformers", "hf_modele": "ustc-community/dfine-xlarge-obj2coco"},
    "rtdetrv2-r50": {"moteur": "transformers", "hf_modele": "PekingU/rtdetr_v2_r50vd"},
}
SORTIE = RACINE / "data/output/comparaison_trackers"
CLES = ["detection_rappel", "suivi_brut_IDF1", "corrige_IDF1", "corrige_changements", "effectifs_ecart",
        "corrige_personnes_en_trop"]  # fmt: skip


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--trackers", nargs="*", default=TRACKERS)
    a.add_argument("--detecteurs", nargs="*", default=list(DETECTEURS))
    args = a.parse_args()
    logging.basicConfig(level=logging.WARNING)
    chemin = SORTIE / "resultats.json"
    resultats = json.load(open(chemin)) if chemin.exists() else {}

    for det in args.detecteurs:
        for tracker in args.trackers:
            cfg = charger_config(modifications={"detection": DETECTEURS[det], "suivi": {"tracker": tracker}})
            cle = "%s / %s" % (det, tracker)
            resultats[cle] = {}
            t0 = time.time()
            for texte in EXTRAITS:
                x = Extrait.depuis_texte(texte)
                dossier = SORTIE / det / tracker / x.dossier.name
                cache = fichier_cache(cfg, x.dossier)
                suivi.lancer(x.video, x.points_cles, dossier, cfg, x.debut_s, DUREE_S, gt=GT, sequence=x.sequence,
                             sans_video=True, cache=cache)  # fmt: skip
                equipes.lancer(x.video, dossier, cfg, sans_video=True)
                correction.lancer(x.video, dossier, cfg, gt=GT, sequence=x.sequence, sans_video=True)
                m = mesurer_dossier(dossier)
                resultats[cle][x.nom] = {k: m[k] for k in CLES}
            moyenne = {k: round(sum(v[k] for v in resultats[cle].values()) / len(EXTRAITS), 4) for k in CLES}
            resultats[cle]["moyenne"] = moyenne
            print("%-34s IDF1 brut %.3f  IDF1 corrigé %.3f  changements %5.1f  effectifs %.1f  (%.0f s)" % (
                cle, moyenne["suivi_brut_IDF1"], moyenne["corrige_IDF1"], moyenne["corrige_changements"],
                moyenne["effectifs_ecart"], time.time() - t0), flush=True)  # fmt: skip
            SORTIE.mkdir(parents=True, exist_ok=True)
            json.dump(resultats, open(chemin, "w"), indent=2, ensure_ascii=False)
    print("Résultats : %s" % chemin.relative_to(RACINE))


if __name__ == "__main__":
    main()
