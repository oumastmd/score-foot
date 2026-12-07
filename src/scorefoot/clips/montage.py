"""A1 (fenêtres) et A2 (montage) : un clip par joueur à partir d'une liste d'actions.

Une action est (joueur, image, type). Son clip commence quelques secondes avant l'image de l'action et finit
quelques secondes après ; les fenêtres qui se chevauchent pour un même joueur sont fusionnées pour ne pas
répéter les mêmes images. Le montage d'un joueur est la suite de ses fenêtres, coupées avec ffmpeg (H.264).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

COLONNES_ACTIONS = ["joueur", "image", "type"]


def fenetres(actions: pd.DataFrame, fps: float, avant_s: float, apres_s: float, nb_images: int) -> pd.DataFrame:
    """Une fenêtre [debut, fin) en images par action, bornée à la vidéo. Colonnes : joueur, debut, fin, types."""
    manque = set(COLONNES_ACTIONS) - set(actions.columns)
    if manque:
        raise ValueError("Colonnes manquantes dans les actions : %s" % ", ".join(sorted(manque)))
    avant, apres = int(round(avant_s * fps)), int(round(apres_s * fps))
    debut = (actions.image - avant).clip(lower=0)
    fin = (actions.image + apres).clip(upper=nb_images)
    return pd.DataFrame({"joueur": actions.joueur, "debut": debut, "fin": fin, "types": actions.type.astype(str)})


def fusionner(f: pd.DataFrame, ecart_max_images: int = 0) -> pd.DataFrame:
    """Fusionne, pour chaque joueur, les fenêtres qui se chevauchent ou sont séparées de moins de `ecart_max_images`."""
    lignes = []
    for joueur, q in f.sort_values(["joueur", "debut"]).groupby("joueur"):
        courant = None
        for r in q.itertuples():
            if courant is not None and r.debut <= courant["fin"] + ecart_max_images:
                courant["fin"] = max(courant["fin"], r.fin)
                courant["types"].append(r.types)
            else:
                if courant is not None:
                    lignes.append(courant)
                courant = {"joueur": joueur, "debut": r.debut, "fin": r.fin, "types": [r.types]}
        if courant is not None:
            lignes.append(courant)
    resultat = pd.DataFrame(lignes, columns=["joueur", "debut", "fin", "types"])
    return resultat.assign(types=resultat.types.map(lambda t: "+".join(t)))


def _ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def couper(video, debut_s: float, duree_s: float, sortie, ffmpeg: str | None = None) -> None:
    """Coupe un segment de `video` (H.264, sans le son) : positionnement avant l'entrée, donc rapide."""
    commande = [ffmpeg or _ffmpeg(), "-v", "error", "-y", "-ss", f"{debut_s:.3f}", "-i", str(video),
                "-t", f"{duree_s:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", str(sortie)]  # fmt: skip
    subprocess.run(commande, check=True, capture_output=True)


def monter(video, segments: pd.DataFrame, fps: float, sortie, ffmpeg: str | None = None) -> Path:
    """Colle bout à bout les segments (colonnes debut, fin en images) d'un joueur dans le fichier `sortie`."""
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        liste = []
        for i, r in enumerate(segments.sort_values("debut").itertuples()):
            morceau = Path(tmp) / f"{i:03d}.mp4"
            couper(video, r.debut / fps, (r.fin - r.debut) / fps, morceau, ffmpeg)
            liste.append(f"file '{morceau}'")
        (Path(tmp) / "liste.txt").write_text("\n".join(liste))
        subprocess.run([ffmpeg or _ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(Path(tmp) / "liste.txt"), "-c", "copy", str(sortie)],
                       check=True, capture_output=True)  # fmt: skip
    return sortie
