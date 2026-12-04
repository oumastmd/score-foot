"""Détection par tuiles : découper une grande image, détecter sur chaque morceau, fusionner.

Utile quand le détecteur travaille à une résolution plus basse que la vidéo : chaque
joueur garde sa taille en pixels au lieu d'être réduit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def positions_tuiles(taille_image: int, taille_tuile: int, chevauchement: int) -> list[int]:
    """Débuts des tuiles le long d'une dimension, la dernière collée au bord."""
    if taille_tuile >= taille_image:
        return [0]
    pas = taille_tuile - chevauchement
    debuts = list(range(0, taille_image - taille_tuile + 1, pas))
    if debuts[-1] + taille_tuile < taille_image:
        debuts.append(taille_image - taille_tuile)
    return debuts


def nms(boites: np.ndarray, scores: np.ndarray, seuil_iou: float) -> np.ndarray:
    """Suppression des non-maxima : indices des boîtes gardées, par score décroissant."""
    ordre = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boites.T
    aires = (x2 - x1) * (y2 - y1)
    gardees = []
    while len(ordre):
        i, reste = ordre[0], ordre[1:]
        gardees.append(i)
        inter = np.clip(np.minimum(x2[i], x2[reste]) - np.maximum(x1[i], x1[reste]), 0, None) * np.clip(
            np.minimum(y2[i], y2[reste]) - np.maximum(y1[i], y1[reste]), 0, None
        )
        iou = inter / (aires[i] + aires[reste] - inter)
        ordre = reste[iou <= seuil_iou]
    return np.array(gardees, dtype=np.int64)


def decouper_en_tuiles(image: np.ndarray, taille_tuile: int, chevauchement: int):
    """Tuiles carrées (au plus `taille_tuile` de côté) et position (x0, y0) de chacune."""
    hauteur, largeur = image.shape[:2]
    positions = [(x0, y0) for y0 in positions_tuiles(hauteur, taille_tuile, chevauchement)
                 for x0 in positions_tuiles(largeur, taille_tuile, chevauchement)]  # fmt: skip
    return [image[y0 : y0 + taille_tuile, x0 : x0 + taille_tuile] for x0, y0 in positions], positions


def sans_bords_interieurs(d: pd.DataFrame, x0: int, y0: int, tuile_h: int, tuile_l: int,
                          image_h: int, image_l: int, marge: float) -> pd.DataFrame:  # fmt: skip
    """Retire les boîtes qui touchent un bord de la tuile situé à l'intérieur de l'image.

    Une personne coupée par ce bord n'y est vue qu'en partie : sa boîte est tronquée. Avec
    un chevauchement plus grand qu'une personne, elle est vue en entier dans la tuile voisine.
    """
    garde = np.ones(len(d), bool)
    if x0 > 0:
        garde &= d.x1.to_numpy() > marge
    if y0 > 0:
        garde &= d.y1.to_numpy() > marge
    if x0 + tuile_l < image_l:
        garde &= d.x2.to_numpy() < tuile_l - marge
    if y0 + tuile_h < image_h:
        garde &= d.y2.to_numpy() < tuile_h - marge
    return d[garde]


def fusionner(detections: Sequence[pd.DataFrame], positions, tailles=None, taille_image=None,
              seuil_nms: float = 0.5, marge_bord: float = 2.0) -> pd.DataFrame:  # fmt: skip
    """Remet les détections de chaque tuile dans le repère de l'image et supprime les doublons (NMS par classe).

    Si `tailles` (hauteur, largeur de chaque tuile) et `taille_image` (hauteur, largeur) sont
    fournis, les boîtes tronquées par un bord intérieur de tuile sont d'abord retirées.
    """
    if tailles is not None:
        detections = [sans_bords_interieurs(d, x0, y0, th, tl, *taille_image, marge_bord)
                      for d, (x0, y0), (th, tl) in zip(detections, positions, tailles, strict=True)]  # fmt: skip
    morceaux = [d.assign(x1=d.x1 + x0, x2=d.x2 + x0, y1=d.y1 + y0, y2=d.y2 + y0)
                for d, (x0, y0) in zip(detections, positions, strict=True)]  # fmt: skip
    non_vides = [m for m in morceaux if len(m)]
    if not non_vides:
        return morceaux[0]
    tout = pd.concat(non_vides, ignore_index=True)
    gardes = []
    for _, groupe in tout.groupby("classe"):
        g = nms(groupe[["x1", "y1", "x2", "y2"]].to_numpy(np.float64), groupe.conf.to_numpy(), seuil_nms)
        gardes.append(groupe.iloc[g])
    resultat = pd.concat(gardes).sort_values("conf", ascending=False, kind="stable").reset_index(drop=True)
    return resultat.astype({"x1": np.float32, "y1": np.float32, "x2": np.float32, "y2": np.float32})


def detecter_par_tuiles(
    image: np.ndarray,
    detecter_lot: Callable[[list[np.ndarray]], Sequence[pd.DataFrame]],
    taille_tuile: int,
    chevauchement: int,
    seuil_nms: float = 0.5,
) -> pd.DataFrame:
    """Détecte sur toutes les tuiles en un seul lot, puis fusionne dans le repère de l'image entière."""
    tuiles, positions = decouper_en_tuiles(image, taille_tuile, chevauchement)
    tailles = [t.shape[:2] for t in tuiles]
    return fusionner(detecter_lot(tuiles), positions, tailles, image.shape[:2], seuil_nms)
