"""Suivi en ligne, image par image : filtre du terrain puis tracker.

Trackers disponibles (réglage `suivi.tracker`) :
- `supervision_bytetrack` : ByteTrack de `supervision` (MIT), déprécié, référence historique ;
- `bytetrack`, `ocsort`, `botsort`, `cbiou`, `sort` : bibliothèque `trackers` (Apache 2.0).
"""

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


TRACKERS = ["supervision_bytetrack", "bytetrack", "ocsort", "botsort", "cbiou", "sort"]


def creer_tracker(cfg: Config, fps: float):
    """Tracker choisi par `suivi.tracker`, avec une fonction qui suit les détections d'une image.

    Les trackers de `trackers` séparent les détections « sûres » au-dessus de
    `seuil_confiance_haute` (0,6 par défaut dans la bibliothèque) : une personne détectée
    avec un score plus bas n'y est jamais suivie. On aligne ce seuil sur notre seuil
    d'activation. Ils renvoient aussi les détections non suivies avec l'identifiant -1,
    qu'on retire.
    """
    s = cfg.suivi
    if s.tracker == "supervision_bytetrack":
        t = sv.ByteTrack(
            track_activation_threshold=s.bytetrack_seuil_activation,
            lost_track_buffer=s.bytetrack_memoire_images,
            minimum_matching_threshold=s.bytetrack_seuil_appariement,
            frame_rate=fps,
            minimum_consecutive_frames=s.bytetrack_images_consecutives,
        )
        return t.update_with_detections
    import trackers  # import tardif : seulement si on l'utilise

    commun = {"lost_track_buffer": s.bytetrack_memoire_images, "frame_rate": fps,
              "minimum_consecutive_frames": s.bytetrack_images_consecutives}  # fmt: skip
    activation = {"track_activation_threshold": s.bytetrack_seuil_activation}
    haute = {"high_conf_det_threshold": s.seuil_confiance_haute}
    if s.tracker == "bytetrack":
        t = trackers.ByteTrackTracker(**commun, **activation, **haute)
    elif s.tracker == "ocsort":
        t = trackers.OCSORTTracker(**commun, **haute)
    elif s.tracker == "botsort":  # caméra fixe : pas de compensation du mouvement de caméra
        t = trackers.BoTSORTTracker(**commun, **activation, **haute, enable_cmc=False)
    elif s.tracker == "cbiou":
        t = trackers.CBIoUTracker(**commun, **activation, **haute)
    elif s.tracker == "sort":
        t = trackers.SORTTracker(**commun, **activation)
    else:
        raise ValueError("Tracker inconnu : %r (choix : %s)" % (s.tracker, ", ".join(TRACKERS)))

    def suivre(det: sv.Detections) -> sv.Detections:
        sortie = t.update(det)
        return sortie[sortie.tracker_id >= 0] if len(sortie) else sortie

    return suivre


class SuiviEnLigne:
    """Tracker (réglage `suivi.tracker`) précédé d'un filtre grossier sur la position des pieds."""

    def __init__(self, cfg: Config, calib: Calibration, fps: float):
        self.cfg, self.calib = cfg, calib
        self.suivre = creer_tracker(cfg, fps)

    def mettre_a_jour(self, frame: int, detections: pd.DataFrame) -> list[tuple]:
        """Traite les détections d'une image ; renvoie les lignes (COLONNES) des personnes suivies."""
        t = self.cfg.terrain
        det = vers_supervision(detections)
        if len(det):
            metres = self.calib.vers_metres(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            det = det[sur_terrain(metres, t.longueur_m, t.largeur_m, self.cfg.suivi.marge_terrain_m)]
        det = self.suivre(det)
        lignes = []
        if len(det):
            xy = self.calib.vers_metres(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            for (x1, y1, x2, y2), tid, c, (X, Y) in zip(det.xyxy, det.tracker_id, det.confidence, xy, strict=True):
                lignes.append((frame, int(tid), x1, y1, x2, y2, float(c), X, Y))
        return lignes
