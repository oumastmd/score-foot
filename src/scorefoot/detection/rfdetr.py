"""Détecteur RF-DETR de Roboflow (licence Apache 2.0 pour les tailles Nano à Large).

⚠️ Ne pas utiliser les tailles XL et 2XL : elles sont sous une autre licence
(Platform Model License). Voir docs/09-licenses.md.

Deux façons de traiter une image 4096 × 1080 aux joueurs minuscules :
- tuiles carrées de `rfdetr_tuile_px` pixels, traitées à leur taille réelle, en un seul lot
  par un prédicteur optimisé (recommandé : 98,6 % de rappel contre 69 à 72 % en image entière) ;
- image entière redimensionnée à `rfdetr_hauteur` × `rfdetr_largeur` (multiples de 32).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scorefoot.config import Detection
from scorefoot.detection.tuiles import decouper_en_tuiles, fusionner

CLASSE_PERSONNE = 1  # identifiant COCO de « person » dans RF-DETR
TAILLES_AUTORISEES = {"nano", "small", "medium", "large"}  # Apache 2.0


def multiple_de_32(n: int) -> int:
    return max(32, int(round(n / 32)) * 32)


class DetecteurRFDETR:
    def __init__(self, reglages: Detection):
        if reglages.rfdetr_taille not in TAILLES_AUTORISEES:
            raise ValueError(
                "Taille RF-DETR %r interdite ou inconnue : seules %s sont sous Apache 2.0."
                % (reglages.rfdetr_taille, sorted(TAILLES_AUTORISEES))
            )
        import rfdetr  # import tardif : dépendance lourde (torch)

        classe = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium,
                  "large": rfdetr.RFDETRLarge}[reglages.rfdetr_taille]  # fmt: skip
        self.reglages = reglages
        self.nom = "rfdetr-" + reglages.rfdetr_taille
        if reglages.rfdetr_tuile_px > 0:
            self.modele = classe(device=reglages.peripherique, resolution=multiple_de_32(reglages.rfdetr_tuile_px))
        else:
            self.modele = classe(device=reglages.peripherique)
        self.predicteur, self.taille_lot = None, None

    def _vers_tableau(self, d) -> pd.DataFrame:
        garde = d.class_id == CLASSE_PERSONNE
        xyxy = d.xyxy[garde].astype(np.float32)
        return pd.DataFrame(
            {
                "x1": xyxy[:, 0],
                "y1": xyxy[:, 1],
                "x2": xyxy[:, 2],
                "y2": xyxy[:, 3],
                "conf": d.confidence[garde].astype(np.float32),
                "classe": np.zeros(int(garde.sum()), np.int64),  # 0 = personne, comme le reste du pipeline
            }
        )

    def _predicteur(self, taille_lot: int):
        """Prédicteur optimisé pour un lot de `taille_lot` tuiles, créé à la première image."""
        if self.predicteur is None or self.taille_lot != taille_lot:
            import torch

            dtype = torch.float16 if self.reglages.rfdetr_demi_precision else torch.float32
            self.predicteur = self.modele.inference(compile=False, batch_size=taille_lot, dtype=dtype)
            self.taille_lot = taille_lot
        return self.predicteur

    def detecter(self, image: np.ndarray) -> pd.DataFrame:
        r = self.reglages
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        if r.rfdetr_tuile_px > 0:
            tuiles, positions = decouper_en_tuiles(rgb, r.rfdetr_tuile_px, r.rfdetr_tuile_chevauchement_px)
            tuiles = [np.ascontiguousarray(t) for t in tuiles]
            sorties = self._predicteur(len(tuiles)).predict(tuiles, threshold=r.confiance_min)
            tailles = [t.shape[:2] for t in tuiles]
            return fusionner([self._vers_tableau(s) for s in sorties], positions, tailles, rgb.shape[:2])
        forme = None if r.rfdetr_hauteur == 0 else (r.rfdetr_hauteur, r.rfdetr_largeur)
        return self._vers_tableau(self.modele.predict(rgb, threshold=r.confiance_min, shape=forme))
