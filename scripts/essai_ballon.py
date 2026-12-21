# ruff: noqa: E501
"""Essai de faisabilité du ballon (S5) : RF-DETR (COCO, « sports ball ») en tuiles, rappel aux images des actions.

À chaque action annotée, le ballon est au pied du joueur (position du ballon annotée, précise à environ 2 m). On
regarde si une détection « ballon » tombe à moins de R mètres de cette position. Mesure seulement.

    .venv/bin/python scripts/essai_ballon.py 117093
"""

import sys

import cv2
import numpy as np
import pandas as pd

from scorefoot.actions.alignement import (
    LARGEUR_M,
    LONGUEUR_M,
    OFF,
    aligner,
    ballon_aux_images,
)
from scorefoot.config import RACINE, charger_config
from scorefoot.detection.rfdetr import DetecteurRFDETR
from scorefoot.detection.tuiles import decouper_en_tuiles, fusionner
from scorefoot.geometrie.calibration import Calibration

CLASSE_BALLON = 37  # « sports ball » (COCO)


def detections_ballon(det: DetecteurRFDETR, image: np.ndarray, seuil: float) -> pd.DataFrame:
    r = det.reglages
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    tuiles, positions = decouper_en_tuiles(rgb, r.rfdetr_tuile_px, r.rfdetr_tuile_chevauchement_px)
    tuiles = [np.ascontiguousarray(t) for t in tuiles]
    sorties = det._predicteur(len(tuiles)).predict(tuiles, threshold=seuil)
    tableaux = []
    for s in sorties:
        garde = s.class_id == CLASSE_BALLON
        xyxy = s.xyxy[garde].astype(np.float32)
        tableaux.append(pd.DataFrame({"x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3],
                                      "conf": s.confidence[garde].astype(np.float32),
                                      "classe": np.zeros(int(garde.sum()), np.int64)}))  # fmt: skip
    return fusionner(tableaux, positions, [t.shape[:2] for t in tuiles], rgb.shape[:2])


def main(sequence: str) -> None:
    cfg = charger_config(modifications={"detection": {
        "moteur": "rfdetr", "rfdetr_tuile_px": 1088, "rfdetr_demi_precision": True, "confiance_min": 0.05}})  # fmt: skip
    det = DetecteurRFDETR(cfg.detection)
    calib = Calibration.depuis_points_cles(OFF / f"raw/{sequence}/{sequence}_keypoints.json")
    al, e, _, _ = aligner(sequence)
    e = e[e.label != "OUT"].reset_index(drop=True)  # le ballon sort du jeu : position moins sûre
    attendu = ballon_aux_images(sequence, al.mi_temps, e.frame.to_numpy())
    images = set(e.image_clip.tolist())
    cap = cv2.VideoCapture(str(RACINE / f"data/raw/soccertrack_v2/videos/{sequence}.mp4"))
    resultats = []
    for f in range(max(images) + 1):
        if f not in images:
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok:
            continue
        d = detections_ballon(det, img, 0.05)
        i = int(np.nonzero(e.image_clip.to_numpy() == f)[0][0])
        if len(d):
            centre = np.c_[(d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2]
            m = calib.vers_metres(centre)
            dist = np.hypot(m[:, 0] - attendu[i, 0], m[:, 1] - attendu[i, 1])
            dans = (m[:, 0] >= 0) & (m[:, 0] <= LONGUEUR_M) & (m[:, 1] >= 0) & (m[:, 1] <= LARGEUR_M)
        else:
            dist, dans, d = np.zeros(0), np.zeros(0, bool), d
        resultats.append((f, d.conf.to_numpy(), dist, dans, d.y2.to_numpy() - d.y1.to_numpy() if len(d) else np.zeros(0)))
    n = len(resultats)
    print("%s : %d actions testées (hors sorties de jeu)" % (sequence, n))
    for seuil in (0.05, 0.1, 0.2, 0.3, 0.5):
        for R in (3.0, 6.0):
            trouve = sum(bool(((c >= seuil) & (d <= R)).any()) for _, c, d, _, _ in resultats)
            fp = np.mean([((c >= seuil) & (d > R) & dd).sum() for _, c, d, dd, _ in resultats])
            print("confiance ≥ %.2f, à moins de %.0f m : ballon trouvé %3d / %d (%.0f %%) ; fausses détections sur le terrain par image : %.2f"
                  % (seuil, R, trouve, n, 100 * trouve / n, fp))  # fmt: skip
    hauteurs = np.concatenate([h[(d <= 6)] for _, c, d, _, h in resultats if len(c)]) if n else []
    if len(hauteurs):
        print("hauteur médiane des ballons trouvés : %.1f px" % np.median(hauteurs))


if __name__ == "__main__":
    main(sys.argv[1])
