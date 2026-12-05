"""Recherche : compare des détecteurs sur un échantillon d'images des extraits de référence.

Pour chaque configuration : rappel des joueurs annotés (IoU ≥ 0,5 et ≥ 0,3), nombre de
personnes détectées sur le terrain (à 6 m près) en plus des joueurs annotés, et temps par image.
Les joueurs annotés sont les 22 de SoccerTrack v2 (sans les arbitres) : une partie des
« personnes en plus » sont donc les arbitres.

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/comparer_detecteurs.py [--images-par-extrait 10]
Résultats : data/output/comparaison_detecteurs.json
"""

import argparse
import json
import time

import cv2
import numpy as np

from scorefoot.config import RACINE, charger_config
from scorefoot.etapes.suivi import creer_detecteur
from scorefoot.evaluation.metriques import appariements
from scorefoot.geometrie.calibration import Calibration
from scorefoot.io.soccertrack import charger_gt
from scorefoot.regression import EXTRAITS, GT, Extrait
from scorefoot.suivi.filtres import sur_terrain

CONFIGURATIONS = {
    "yolo11m-4096 (référence, AGPL)": {"moteur": "ultralytics"},
    "rfdetr-medium-576": {"moteur": "rfdetr"},
    "rfdetr-medium-544x2048": {"moteur": "rfdetr", "rfdetr_hauteur": 544, "rfdetr_largeur": 2048},
    "rfdetr-medium-768x2880": {"moteur": "rfdetr", "rfdetr_hauteur": 768, "rfdetr_largeur": 2880},
    "rfdetr-medium-tuiles-1088": {"moteur": "rfdetr", "rfdetr_tuile_px": 1088},
    "rfdetr-medium-tuiles-1088-float16": {"moteur": "rfdetr", "rfdetr_tuile_px": 1088, "rfdetr_demi_precision": True},
    "rfdetr-medium-tuiles-640": {"moteur": "rfdetr", "rfdetr_tuile_px": 640, "rfdetr_tuile_chevauchement_px": 96},
    "rfdetr-large-tuiles-1088": {"moteur": "rfdetr", "rfdetr_taille": "large", "rfdetr_tuile_px": 1088},
    "dfine-x-coco-tuiles-1088": {"moteur": "transformers", "hf_modele": "ustc-community/dfine-xlarge-coco"},
    "dfine-x-coco-tuiles-1088-entree-640": {
        "moteur": "transformers",
        "hf_modele": "ustc-community/dfine-xlarge-coco",
        "hf_taille_entree": 640,
    },
    "dfine-x-coco-tuiles-640": {
        "moteur": "transformers",
        "hf_modele": "ustc-community/dfine-xlarge-coco",
        "hf_tuile_px": 640,
        "hf_tuile_chevauchement_px": 96,
        "hf_taille_entree": 640,
    },
    "dfine-l-coco-tuiles-1088": {"moteur": "transformers", "hf_modele": "ustc-community/dfine-large-coco"},
    "dfine-x-obj2coco-tuiles-1088": {"moteur": "transformers", "hf_modele": "ustc-community/dfine-xlarge-obj2coco"},
    "rtdetrv2-r50-tuiles-1088": {"moteur": "transformers", "hf_modele": "PekingU/rtdetr_v2_r50vd"},
    "rfdetr-large-tuiles-1088-float16": {
        "moteur": "rfdetr",
        "rfdetr_taille": "large",
        "rfdetr_tuile_px": 1088,
        "rfdetr_demi_precision": True,
    },
}


def echantillon(images_par_extrait):
    """(extrait, numéro d'image, image BGR, boîtes annotées, calibration), réparties sur les 30 s."""
    for texte in EXTRAITS:
        x = Extrait.depuis_texte(texte)
        cap = cv2.VideoCapture(str(x.video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        f0 = int(round(x.debut_s * fps))
        frames = [f0 + int(i * 30 * fps / images_par_extrait) for i in range(images_par_extrait)]
        gt = charger_gt(GT, x.sequence, frames)
        calib = Calibration.depuis_points_cles(x.points_cles)
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            _, img = cap.read()
            yield x.nom, f, img, gt[gt.frame == f][["x1", "y1", "x2", "y2"]].to_numpy(), calib
        cap.release()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--images-par-extrait", type=int, default=10)
    a.add_argument("--configurations", nargs="*", help="noms à tester (par défaut : toutes)")
    args = a.parse_args()
    images = list(echantillon(args.images_par_extrait))
    resultats = {}
    for nom, modifs in CONFIGURATIONS.items():
        if args.configurations and nom not in args.configurations:
            continue
        cfg = charger_config(modifications={"detection": modifs})
        detecteur = creer_detecteur(cfg)
        detecteur.detecter(images[0][2])  # préchauffage du GPU
        n_gt = ok50 = ok30 = en_plus = 0
        par_extrait, temps = {}, 0.0
        for extrait, _, img, gt, calib in images:
            t = time.time()
            d = detecteur.detecter(img)
            temps += time.time() - t
            boites = d[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
            if len(boites):
                pieds = np.c_[(boites[:, 0] + boites[:, 2]) / 2, boites[:, 3]]
                boites = boites[sur_terrain(calib.vers_metres(pieds), 105, 68, 6.0)]
            a50, a30 = len(appariements(gt, boites, 0.5)), len(appariements(gt, boites, 0.3))
            n_gt, ok50, ok30, en_plus = n_gt + len(gt), ok50 + a50, ok30 + a30, en_plus + len(boites) - a50
            e = par_extrait.setdefault(extrait, [0, 0])
            e[0], e[1] = e[0] + a50, e[1] + len(gt)
        resultats[nom] = {
            "rappel_iou50": round(ok50 / n_gt, 4),
            "rappel_iou30": round(ok30 / n_gt, 4),
            "personnes_en_plus_par_image": round(en_plus / len(images), 2),
            "secondes_par_image": round(temps / len(images), 3),
            "rappel_par_extrait": {k: round(v[0] / v[1], 3) for k, v in par_extrait.items()},
        }
        print("%-32s rappel %.3f (IoU 0,3 : %.3f)  en plus %5.1f/image  %.2f s/image  %s" % (
            nom, ok50 / n_gt, ok30 / n_gt, en_plus / len(images), temps / len(images),
            resultats[nom]["rappel_par_extrait"]), flush=True)  # fmt: skip
        del detecteur
    sortie = RACINE / "data/output/comparaison_detecteurs.json"
    json.dump({"images": len(images), "resultats": resultats}, open(sortie, "w"), indent=2, ensure_ascii=False)
    print("Résultats dans %s" % sortie.relative_to(RACINE))


if __name__ == "__main__":
    main()
