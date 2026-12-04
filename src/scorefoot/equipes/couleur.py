"""Couleur du maillot d'une personne détectée."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from scorefoot.config import Equipes


def couleur_maillot(img: np.ndarray, x1, y1, x2, y2, r: Equipes) -> np.ndarray | None:
    """Couleur médiane (Lab OpenCV, 0-255) du haut du maillot, sans la pelouse.

    On garde une bande horizontale au niveau des épaules et du torse, et le centre de la
    largeur (on évite les bras et le fond). Les pixels de pelouse (teinte verte assez
    saturée) sont retirés. Renvoie None si la zone est trop petite.
    """
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + r.bande_haut * h), int(y1 + r.bande_bas * h)
    xa, xb = int(x1 + r.bande_gauche * w), int(x1 + r.bande_droite * w)
    H, W = img.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    if yb - ya < 3 or xb - xa < 3:
        return None
    zone = img[ya:yb, xa:xb]
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(zone, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    pelouse = (
        (hsv[:, 0] >= r.pelouse_teinte_min)
        & (hsv[:, 0] <= r.pelouse_teinte_max)
        & (hsv[:, 1] >= r.pelouse_saturation_min)
    )
    lab = lab[~pelouse]
    if len(lab) < r.pixels_min:
        return None
    return np.median(lab, axis=0)


def extraire_couleurs(video: str, pred: pd.DataFrame, pas: int, r: Equipes) -> pd.DataFrame:
    """Couleur du maillot de chaque détection, une image sur `pas`. Colonnes frame, track_id, L, a, b."""
    frames = sorted(pred.frame.unique())
    garder = set(frames[::pas])
    par_image = {f: p for f, p in pred.groupby("frame")}
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    lignes = []
    for f in range(frames[0], frames[-1] + 1):
        ok, img = cap.read()
        if not ok:
            break
        if f not in garder or f not in par_image:
            continue
        for d in par_image[f].itertuples():
            c = couleur_maillot(img, d.x1, d.y1, d.x2, d.y2, r)
            if c is not None:
                lignes.append((f, d.track_id, *c))
    cap.release()
    return pd.DataFrame(lignes, columns=["frame", "track_id", "L", "a", "b"])
