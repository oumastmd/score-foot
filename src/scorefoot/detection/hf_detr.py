"""Détecteurs DETR de la bibliothèque `transformers` (Apache 2.0) : D-FINE, RT-DETRv2.

Poids publiés sous Apache 2.0 sur Hugging Face, par exemple :
- `ustc-community/dfine-xlarge-coco`, `ustc-community/dfine-large-coco` (COCO seul) ;
- `ustc-community/dfine-xlarge-obj2coco` (pré-entraîné sur Objects365, puis COCO) ;
- `PekingU/rtdetr_v2_r50vd`, `PekingU/rtdetr_v2_r101vd`.
Ces modèles acceptent une taille d'entrée libre (ancres calculées à chaque image) : on les
branche sur la même découpe en tuiles que RF-DETR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scorefoot.config import Detection
from scorefoot.detection.tuiles import decouper_en_tuiles, fusionner


class DetecteurTransformers:
    def __init__(self, reglages: Detection):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.reglages = reglages
        self.nom = reglages.hf_modele.split("/")[-1]
        self.torch = torch
        self.dtype = torch.float16 if reglages.hf_demi_precision else torch.float32
        self.processeur = AutoImageProcessor.from_pretrained(reglages.hf_modele)
        self.modele = AutoModelForObjectDetection.from_pretrained(reglages.hf_modele, torch_dtype=self.dtype)
        self.modele.to(reglages.peripherique).eval()
        personnes = [int(k) for k, v in self.modele.config.id2label.items() if v == "person"]
        if len(personnes) != 1:
            raise ValueError("Classe « person » introuvable dans %s" % reglages.hf_modele)
        self.classe_personne = personnes[0]

    def _detecter_lot(self, images_rgb: list[np.ndarray], taille: tuple[int, int]) -> list[pd.DataFrame]:
        r = self.reglages
        taille_dict = {"height": taille[0], "width": taille[1]}
        entrees = self.processeur(images=images_rgb, size=taille_dict, return_tensors="pt")
        pixels = entrees["pixel_values"].to(r.peripherique, dtype=self.dtype)
        with self.torch.no_grad():
            sorties = self.modele(pixel_values=pixels)
        sorties.logits, sorties.pred_boxes = sorties.logits.float(), sorties.pred_boxes.float()
        resultats = self.processeur.post_process_object_detection(
            sorties, threshold=r.confiance_min, target_sizes=[im.shape[:2] for im in images_rgb]
        )
        tableaux = []
        for res in resultats:
            garde = (res["labels"] == self.classe_personne).cpu().numpy()
            xyxy = res["boxes"].cpu().numpy()[garde].astype(np.float32)
            tableaux.append(
                pd.DataFrame(
                    {
                        "x1": xyxy[:, 0],
                        "y1": xyxy[:, 1],
                        "x2": xyxy[:, 2],
                        "y2": xyxy[:, 3],
                        "conf": res["scores"].cpu().numpy()[garde].astype(np.float32),
                        "classe": np.zeros(int(garde.sum()), np.int64),
                    }
                )
            )
        return tableaux

    def detecter(self, image: np.ndarray) -> pd.DataFrame:
        r = self.reglages
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        if r.hf_tuile_px > 0:
            tuiles, positions = decouper_en_tuiles(rgb, r.hf_tuile_px, r.hf_tuile_chevauchement_px)
            tailles = [t.shape[:2] for t in tuiles]
            lot = self._detecter_lot([np.ascontiguousarray(t) for t in tuiles], (r.hf_taille_entree,) * 2)
            return fusionner(lot, positions, tailles, rgb.shape[:2])
        return self._detecter_lot([rgb], (r.hf_taille_entree, r.hf_taille_entree))[0]
