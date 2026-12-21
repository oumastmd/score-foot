# ruff: noqa: E501
"""Mesure du détecteur de ballon AFFINÉ (TeamTrack) aux images des actions annotées de SoccerTrack v2.

Même protocole que `essai_ballon.py` (RF-DETR générique) : à chaque action, le ballon est au pied du joueur ; une
détection à moins de R mètres de cette position compte. Le modèle n'a jamais vu SoccerTrack v2 (autre caméra, autre stade).

    .venv/bin/python scripts/essai_ballon_modele.py 117093 data/kaggle_sortie_ballon/resultats/ballon/modele/checkpoint_best_total.pth
"""

import sys

import cv2
import numpy as np
import pandas as pd

from scorefoot.actions.alignement import LARGEUR_M, LONGUEUR_M, OFF, aligner, ballon_aux_images
from scorefoot.config import RACINE
from scorefoot.detection.tuiles import decouper_en_tuiles, fusionner
from scorefoot.geometrie.calibration import Calibration

TUILE, CHEVAUCHEMENT = 640, 128


def charger(poids: str):
    import rfdetr

    return rfdetr.RFDETRMedium(pretrain_weights=poids, num_classes=1, resolution=TUILE, device="mps")


def detecter(modele, predicteur, image: np.ndarray, seuil: float) -> pd.DataFrame:
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    tuiles, positions = decouper_en_tuiles(rgb, TUILE, CHEVAUCHEMENT)
    tuiles = [np.ascontiguousarray(t) for t in tuiles]
    sorties = predicteur.predict(tuiles, threshold=seuil)
    tableaux = []
    for s in sorties:
        b = s.xyxy.astype(np.float32)
        tableaux.append(pd.DataFrame({"x1": b[:, 0], "y1": b[:, 1], "x2": b[:, 2], "y2": b[:, 3],
                                      "conf": s.confidence.astype(np.float32), "classe": np.zeros(len(b), np.int64)}))  # fmt: skip
    return fusionner(tableaux, positions, [t.shape[:2] for t in tuiles], rgb.shape[:2])


def main(sequence: str, poids: str) -> None:
    modele = charger(poids)
    predicteur = modele.inference(compile=False, batch_size=14, dtype=__import__("torch").float32)
    calib = Calibration.depuis_points_cles(OFF / f"raw/{sequence}/{sequence}_keypoints.json")
    al, e, _, _ = aligner(sequence)
    e = e[e.label != "OUT"].reset_index(drop=True)
    attendu = ballon_aux_images(sequence, al.mi_temps, e.frame.to_numpy())
    images = e.image_clip.to_numpy()
    cap = cv2.VideoCapture(str(RACINE / f"data/raw/soccertrack_v2/videos/{sequence}.mp4"))
    resultats = []
    for f in range(int(images.max()) + 1):
        if f not in set(images.tolist()):
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok:
            continue
        d = detecter(modele, predicteur, img, 0.05)
        i = int(np.nonzero(images == f)[0][0])
        if len(d):
            m = calib.vers_metres(np.c_[(d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2])
            dist = np.hypot(m[:, 0] - attendu[i, 0], m[:, 1] - attendu[i, 1])
            dans = (m[:, 0] >= 0) & (m[:, 0] <= LONGUEUR_M) & (m[:, 1] >= 0) & (m[:, 1] <= LARGEUR_M)
        else:
            dist, dans = np.zeros(0), np.zeros(0, bool)
        resultats.append((d.conf.to_numpy(), dist, dans))
    n = len(resultats)
    print("%s : %d actions testées (hors sorties de jeu), modèle affiné sur TeamTrack" % (sequence, n))
    for seuil in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        for R in (3.0, 6.0):
            trouve = sum(bool(((c >= seuil) & (d <= R)).any()) for c, d, _ in resultats)
            meilleur = sum(bool(len(c) and c.argmax() is not None and (c >= seuil)[c.argmax()] and d[c.argmax()] <= R) for c, d, _ in resultats)
            fp = np.mean([((c >= seuil) & (d > R) & dd).sum() for c, d, dd in resultats])
            print("confiance ≥ %.2f, à moins de %.0f m : ballon trouvé %3d / %d (%.0f %%), meilleur candidat seul %3.0f %% ; fausses détections sur le terrain par image : %.2f"
                  % (seuil, R, trouve, n, 100 * trouve / n, 100 * meilleur / n, fp))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
