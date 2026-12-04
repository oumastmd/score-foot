"""Lecture des informations d'une vidéo et écriture d'une vidéo annotée (ffmpeg)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg


@dataclass(frozen=True)
class InfosVideo:
    fps: float
    largeur: int
    hauteur: int
    nb_images: int


def infos_video(chemin) -> InfosVideo:
    if not Path(chemin).exists():
        raise FileNotFoundError("Vidéo introuvable : %s (voir `scorefoot telecharger`)" % chemin)
    cap = cv2.VideoCapture(str(chemin))
    infos = InfosVideo(
        cap.get(cv2.CAP_PROP_FPS),
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return infos


def ouvrir_ecriture(chemin, largeur: int, hauteur: int, fps: float):
    """Générateur ffmpeg (H.264) prêt à recevoir des images BGR avec `.send(image)` ; fermer avec `.close()`."""
    sortie = imageio_ffmpeg.write_frames(
        str(chemin),
        (largeur, hauteur),
        pix_fmt_in="bgr24",
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=8,
        ffmpeg_log_level="error",
        output_params=["-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"],
    )
    sortie.send(None)
    return sortie
