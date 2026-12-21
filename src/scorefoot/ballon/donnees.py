"""Jeu d'entraînement du détecteur de ballon, tiré de TeamTrack (football, caméra fisheye fixe, format MOT).

Chaque clip MOT (`img1.mp4`, `gt/gt.txt`) contient 22 joueurs et le ballon. Pour chaque image retenue on découpe :
- une tuile **positive** de `taille` px à l'échelle réelle, avec le ballon à une position aléatoire ;
- une tuile **négative** sans ballon (joueurs, lignes, public : ce que le détecteur doit apprendre à ignorer).
Les images où le ballon est caché derrière un joueur sont écartées : sa boîte n'y est qu'une estimation.
Sortie : format COCO (`<sortie>/<découpe>/_annotations.coco.json` et les images), lu par RF-DETR.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLONNES_GT = ["frame", "id", "x", "y", "w", "h", "c", "a", "b", "d"]


def lire_gt(chemin) -> pd.DataFrame:
    """gt.txt au format MOT : frame (à partir de 1), identifiant, x, y, w, h (pixels, coin haut gauche)."""
    return pd.read_csv(chemin, header=None, names=COLONNES_GT, usecols=range(6))


def identifier_ballon(gt: pd.DataFrame) -> int | None:
    """Identifiant du ballon : la piste dont la plus grande dimension médiane est la plus petite, à peu près carrée.

    Renvoie None si aucune piste ne ressemble à un ballon (moins de 40 px, rapport hauteur/largeur de 0,5 à 2).
    """
    t = gt.groupby("id").agg(w=("w", "median"), h=("h", "median"))
    t["taille"] = t[["w", "h"]].max(axis=1)
    i = t.taille.idxmin()
    ok = t.taille[i] <= 40 and 0.5 <= t.h[i] / t.w[i] <= 2.0
    return int(i) if ok else None


def balle_cachee(boite: np.ndarray, joueurs: np.ndarray, seuil: float = 0.7) -> bool:
    """Vrai si au moins `seuil` de la boîte du ballon est à l'intérieur de la boîte d'un joueur (x, y, w, h)."""
    x, y, w, h = boite
    for jx, jy, jw, jh in joueurs:
        ix = max(0.0, min(x + w, jx + jw) - max(x, jx))
        iy = max(0.0, min(y + h, jy + jh) - max(y, jy))
        if ix * iy >= seuil * w * h:
            return True
    return False


def tuile_positive(boite, largeur: int, hauteur: int, taille: int, rng) -> tuple[int, int]:
    """Coin haut gauche d'une tuile qui contient entièrement la boîte (x, y, w, h), sans sortir de l'image."""
    x, y, w, h = boite
    x0_min, x0_max = max(0, int(np.ceil(x + w - taille))), min(int(x), largeur - taille)
    y0_min, y0_max = max(0, int(np.ceil(y + h - taille))), min(int(y), hauteur - taille)
    if x0_min > x0_max or y0_min > y0_max:  # boîte contre un bord de l'image : on centre au mieux
        centre = (x + w / 2 - taille / 2, y + h / 2 - taille / 2)
        return int(np.clip(centre[0], 0, largeur - taille)), int(np.clip(centre[1], 0, hauteur - taille))
    return int(rng.integers(x0_min, x0_max + 1)), int(rng.integers(y0_min, y0_max + 1))


def tuile_negative(boite, largeur: int, hauteur: int, taille: int, rng, essais: int = 50):
    """Coin d'une tuile qui ne touche pas la boîte du ballon (marge de 10 px) ; None si on n'en trouve pas."""
    x, y, w, h = boite
    for _ in range(essais):
        x0, y0 = int(rng.integers(0, largeur - taille + 1)), int(rng.integers(0, hauteur - taille + 1))
        if x + w + 10 < x0 or x - 10 > x0 + taille or y + h + 10 < y0 or y - 10 > y0 + taille:
            return x0, y0
    return None


def tuiles_du_clip(video, gt_chemin, dossier: Path, taille: int, pas: int, rng, images: list, annotations: list):
    """Ajoute les tuiles d'un clip (fichiers dans `dossier`, entrées COCO dans `images` et `annotations`).

    Renvoie False si le clip est ignoré (aucune piste ne ressemble à un ballon), sinon True.
    """
    gt = lire_gt(gt_chemin)
    ballon = identifier_ballon(gt)
    if ballon is None:
        return False
    b = gt[gt.id == ballon].set_index("frame")
    joueurs = {f: g[["x", "y", "w", "h"]].to_numpy() for f, g in gt[gt.id != ballon].groupby("frame")}
    cap = cv2.VideoCapture(str(video))
    largeur, hauteur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    for f in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if f % pas or (f + 1) not in b.index:  # les images du gt commencent à 1
            cap.grab()
            continue
        ok, img = cap.read()
        r = b.loc[f + 1]
        boite = np.array([r.x, r.y, r.w, r.h], float)
        if not ok or balle_cachee(boite, joueurs.get(f + 1, np.zeros((0, 4)))):
            continue
        for positive in (True, False):
            tirer = tuile_positive if positive else tuile_negative
            coin = tirer(boite, largeur, hauteur, taille, rng)
            if coin is None:
                continue
            x0, y0 = coin
            nom = "%s_%05d_%s.jpg" % (Path(video).parent.name, f, "p" if positive else "n")
            tuile = img[y0 : y0 + taille, x0 : x0 + taille]
            cv2.imwrite(str(dossier / nom), tuile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            images.append({"id": len(images) + 1, "file_name": nom, "width": taille, "height": taille})
            if positive:
                position = [float(boite[0] - x0), float(boite[1] - y0), float(boite[2]), float(boite[3])]
                annotations.append({"id": len(annotations) + 1, "image_id": len(images), "category_id": 1,
                                    "bbox": position, "area": float(boite[2] * boite[3]), "iscrowd": 0})  # fmt: skip
    cap.release()
    return True


def construire(clips: dict[str, list], sortie, taille: int = 640, pas: int = 5, graine: int = 0) -> dict:
    """Écrit le jeu COCO. `clips` : {découpe: [(vidéo, gt.txt), ...]}, par exemple {"train": [...], "valid": [...]}."""
    rng = np.random.default_rng(graine)
    bilan = {}
    for decoupe, liste in clips.items():
        dossier = Path(sortie) / decoupe
        dossier.mkdir(parents=True, exist_ok=True)
        images, annotations, ignores = [], [], 0
        for video, gt_chemin in liste:
            ignores += 0 if tuiles_du_clip(video, gt_chemin, dossier, taille, pas, rng, images, annotations) else 1
        coco = {"images": images, "annotations": annotations,
                "categories": [{"id": 0, "name": "objets", "supercategory": "none"},
                               {"id": 1, "name": "ballon", "supercategory": "objets"}]}  # fmt: skip
        json.dump(coco, open(dossier / "_annotations.coco.json", "w"))
        bilan[decoupe] = {"images": len(images), "ballons": len(annotations), "clips_ignores": ignores}
    return bilan
