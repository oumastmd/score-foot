"""Banc d'essai des détecteurs : même script sur le Mac (MPS) et sur Kaggle (CUDA).

Lit un dossier préparé par preparer_banc.py :
    images/<sequence>_<image>.jpg, gt.parquet, points_cles/<sequence>.json, code/ (src/scorefoot, configs)
Pour chaque détecteur : rappel des joueurs annotés (IoU ≥ 0,5) parmi les personnes sur le terrain
(à 6 m près), personnes en plus, et temps par image (GPU synchronisé).

Usage :
    python banc_detecteurs.py --banc DOSSIER --sortie resultats.json [--peripherique cuda|mps]
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CONFIGURATIONS = {
    "rfdetr-medium-tuiles-1088-float32": {"moteur": "rfdetr", "rfdetr_tuile_px": 1088},
    "rfdetr-medium-tuiles-1088-float16": {"moteur": "rfdetr", "rfdetr_tuile_px": 1088, "rfdetr_demi_precision": True},
    "yolo11m-4096 (référence, AGPL)": {"moteur": "ultralytics", "modele": "yolo11m.pt"},
}


def synchroniser(peripherique):
    import torch

    if peripherique == "cuda":
        torch.cuda.synchronize()
    elif peripherique == "mps":
        torch.mps.synchronize()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--banc", required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--peripherique", default=None, help="cuda, mps ou cpu (par défaut : détecté)")
    a.add_argument("--configurations", nargs="*")
    args = a.parse_args()
    banc = Path(args.banc)
    sys.path.insert(0, str(banc / "code" / "src"))

    import torch

    from scorefoot.config import charger_config
    from scorefoot.etapes.suivi import creer_detecteur
    from scorefoot.evaluation.metriques import appariements
    from scorefoot.geometrie.calibration import Calibration
    from scorefoot.suivi.filtres import sur_terrain

    peripherique = args.peripherique or ("cuda" if torch.cuda.is_available() else "mps")
    gpu = torch.cuda.get_device_name(0) if peripherique == "cuda" else platform.processor() or platform.machine()
    print("Périphérique : %s (%s)" % (peripherique, gpu), flush=True)

    gt = pd.read_parquet(banc / "gt.parquet")
    calibs = {p.stem: Calibration.depuis_points_cles(p) for p in (banc / "points_cles").glob("*.json")}
    images = sorted((banc / "images").glob("*.jpg"))
    resultats = {"peripherique": peripherique, "gpu": gpu, "images": len(images), "configurations": {}}

    for nom, modifs in CONFIGURATIONS.items():
        if args.configurations and nom not in args.configurations:
            continue
        cfg = charger_config(
            banc / "code" / "configs" / "defaut.toml",
            modifications={"detection": {**modifs, "peripherique": peripherique}},
        )
        try:
            detecteur = creer_detecteur(cfg)
        except Exception as e:  # bibliothèque absente, poids indisponibles...
            print("%-36s IMPOSSIBLE : %s" % (nom, e), flush=True)
            resultats["configurations"][nom] = {"erreur": str(e)}
            continue
        premiere = cv2.imread(str(images[0]))
        detecteur.detecter(premiere)  # préchauffage
        n_gt = ok = en_plus = 0
        temps = 0.0
        for chemin in images:
            sequence, frame = chemin.stem.split("_")
            img = cv2.imread(str(chemin))
            synchroniser(peripherique)
            t = time.time()
            d = detecteur.detecter(img)
            synchroniser(peripherique)
            temps += time.time() - t
            boites = d[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
            if len(boites):
                pieds = np.c_[(boites[:, 0] + boites[:, 2]) / 2, boites[:, 3]]
                boites = boites[sur_terrain(calibs[sequence].vers_metres(pieds), 105, 68, 6.0)]
            g = gt[(gt.sequence == sequence) & (gt.frame == int(frame))][["x1", "y1", "x2", "y2"]].to_numpy()
            trouves = len(appariements(g, boites, 0.5))
            n_gt, ok, en_plus = n_gt + len(g), ok + trouves, en_plus + len(boites) - trouves
        r = {
            "rappel_iou50": round(ok / n_gt, 4),
            "personnes_en_plus_par_image": round(en_plus / len(images), 2),
            "secondes_par_image": round(temps / len(images), 3),
        }
        resultats["configurations"][nom] = r
        print("%-36s rappel %.3f  en plus %5.1f/image  %.3f s/image" % (
            nom, r["rappel_iou50"], r["personnes_en_plus_par_image"], r["secondes_par_image"]), flush=True)  # fmt: skip
        del detecteur
    json.dump(resultats, open(args.sortie, "w"), indent=2, ensure_ascii=False)
    print("Résultats : %s" % args.sortie)


if __name__ == "__main__":
    main()
