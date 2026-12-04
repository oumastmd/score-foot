"""Suivi en ligne, image par image : filtre du terrain puis ByteTrack."""

from __future__ import annotations

import numpy as np
import pandas as pd
import supervision as sv

from scorefoot.config import Config
from scorefoot.geometrie.calibration import Calibration
from scorefoot.suivi.filtres import sur_terrain

COLONNES = ["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "X_m", "Y_m"]


def vers_supervision(d: pd.DataFrame) -> sv.Detections:
    """Détections d'une image (colonnes x1, y1, x2, y2, conf, classe) au format `supervision`."""
    return sv.Detections(
        xyxy=d[["x1", "y1", "x2", "y2"]].to_numpy(np.float32).reshape(-1, 4),
        confidence=d.conf.to_numpy(np.float32),
        class_id=d.classe.to_numpy(np.int64),
    )


class SuiviEnLigne:
    """ByteTrack (`supervision`) précédé d'un filtre grossier sur la position des pieds."""

    def __init__(self, cfg: Config, calib: Calibration, fps: float):
        s = cfg.suivi
        self.cfg, self.calib = cfg, calib
        self.tracker = sv.ByteTrack(
            track_activation_threshold=s.bytetrack_seuil_activation,
            lost_track_buffer=s.bytetrack_memoire_images,
            minimum_matching_threshold=s.bytetrack_seuil_appariement,
            frame_rate=fps,
            minimum_consecutive_frames=s.bytetrack_images_consecutives,
        )

    def mettre_a_jour(self, frame: int, detections: pd.DataFrame) -> list[tuple]:
        """Traite les détections d'une image ; renvoie les lignes (COLONNES) des personnes suivies."""
        t = self.cfg.terrain
        det = vers_supervision(detections)
        if len(det):
            metres = self.calib.vers_metres(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            det = det[sur_terrain(metres, t.longueur_m, t.largeur_m, self.cfg.suivi.marge_terrain_m)]
        det = self.tracker.update_with_detections(det)
        lignes = []
        if len(det):
            xy = self.calib.vers_metres(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            for (x1, y1, x2, y2), tid, c, (X, Y) in zip(det.xyxy, det.tracker_id, det.confidence, xy, strict=True):
                lignes.append((frame, int(tid), x1, y1, x2, y2, float(c), X, Y))
        return lignes
