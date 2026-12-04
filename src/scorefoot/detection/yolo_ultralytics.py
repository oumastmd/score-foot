"""Détecteur YOLO d'Ultralytics.

⚠️ Licence AGPL-3.0 : réservé à la recherche locale, interdit dans le produit
commercial (voir docs/09-licences.md). À remplacer par un détecteur Apache 2.0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scorefoot.config import Detection

CLASSE_PERSONNE = 0  # COCO


class DetecteurUltralytics:
    def __init__(self, reglages: Detection):
        from ultralytics import YOLO  # import tardif : la bibliothèque n'est pas requise ailleurs

        self.reglages = reglages
        self.nom = reglages.modele
        self.modele = YOLO(reglages.modele)

    def detecter(self, image: np.ndarray) -> pd.DataFrame:
        r = self.modele.predict(
            image,
            imgsz=self.reglages.taille_image,
            conf=self.reglages.confiance_min,
            classes=[CLASSE_PERSONNE],
            device=self.reglages.peripherique,
            verbose=False,
        )[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        return pd.DataFrame(
            {
                "x1": xyxy[:, 0],
                "y1": xyxy[:, 1],
                "x2": xyxy[:, 2],
                "y2": xyxy[:, 3],
                "conf": r.boxes.conf.cpu().numpy(),
                "classe": r.boxes.cls.cpu().numpy().astype(np.int64),
            }
        )
