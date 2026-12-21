# ruff: noqa: E402, E501
"""Candidats « ballon » (RF-DETR COCO, tuiles de 1088 px, confiance ≥ 0,05) sur un extrait, une image sur `pas`.

Sortie : data/output/ballon_essai/<séquence>_candidats.parquet (image, boîte, confiance, position en mètres).

    .venv/bin/python scripts/essai_ballon_candidats.py 117093 0 3000 2
"""

import sys

import cv2
import numpy as np
import pandas as pd
from essai_ballon import detections_ballon

from scorefoot.actions.alignement import OFF
from scorefoot.config import RACINE, charger_config
from scorefoot.detection.rfdetr import DetecteurRFDETR
from scorefoot.geometrie.calibration import Calibration


def main(sequence: str, debut: int, fin: int, pas: int) -> None:
    cfg = charger_config(modifications={"detection": {
        "moteur": "rfdetr", "rfdetr_tuile_px": 1088, "rfdetr_demi_precision": True, "confiance_min": 0.05}})  # fmt: skip
    det = DetecteurRFDETR(cfg.detection)
    calib = Calibration.depuis_points_cles(OFF / f"raw/{sequence}/{sequence}_keypoints.json")
    cap = cv2.VideoCapture(str(RACINE / f"data/raw/soccertrack_v2/videos/{sequence}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, debut)
    lignes = []
    for f in range(debut, fin):
        if (f - debut) % pas:
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok:
            break
        d = detections_ballon(det, img, 0.05)
        if len(d):
            m = calib.vers_metres(np.c_[(d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2])
            lignes.append(d.assign(frame=f, X_m=m[:, 0], Y_m=m[:, 1]))
        if (f - debut) % (pas * 100) == 0:
            print("image", f, flush=True)
    sortie = RACINE / "data/output/ballon_essai"
    sortie.mkdir(parents=True, exist_ok=True)
    pd.concat(lignes, ignore_index=True).to_parquet(sortie / f"{sequence}_candidats.parquet")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
