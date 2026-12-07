"""Montage recadré ou surligné : le joueur ciblé reste lisible dans le panorama de 4096 px.

- `recadre` : une vue de `vue_largeur_px` × `vue_hauteur_px` suit le joueur (centre lissé sur `lissage_s`), agrandie
  à `sortie_largeur_px` de large ;
- `surligne` : le panorama entier, réduit, avec le joueur entouré.
Dans les deux cas : ellipse à ses pieds et son numéro. Les images où sa piste est perdue sont comblées entre les
images voisines (il est masqué un instant, pas disparu).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scorefoot.config import Clips
from scorefoot.io.video import ouvrir_ecriture
from scorefoot.suivi.lissage import lisser_serie

JAUNE = (0, 230, 255)  # BGR


def boites_du_joueur(boites: pd.DataFrame, debut: int, fin: int) -> pd.DataFrame | None:
    """x1, y1, x2, y2 pour chaque image de [debut, fin), trous comblés ; None si le joueur n'est jamais vu ici.

    `boites` : colonnes frame, x1, y1, x2, y2 (déjà limitées au joueur, une ligne par image au plus).
    """
    q = boites[(boites.frame >= debut) & (boites.frame < fin)].drop_duplicates("frame").set_index("frame")
    if q.empty:
        return None
    pleine = q[["x1", "y1", "x2", "y2"]].reindex(range(debut, fin)).astype(float)
    return pleine.interpolate(limit_direction="both")


def centres_lisses(b: pd.DataFrame, fenetre: int) -> np.ndarray:
    """Centre (milieu, bas de la boîte) de chaque image, lissé : la vue ne tremble pas."""
    c = np.c_[(b.x1 + b.x2) / 2, b.y2]
    return np.c_[lisser_serie(c[:, 0], fenetre), lisser_serie(c[:, 1], fenetre)]


def vue(centre: np.ndarray, largeur_vue: float, hauteur_vue: float, largeur: int, hauteur: int):
    """Coin haut gauche (entiers) de la vue centrée sur `centre`, sans sortir de l'image."""
    x0 = int(np.clip(centre[0] - largeur_vue / 2, 0, max(largeur - largeur_vue, 0)))
    y0 = int(np.clip(centre[1] - hauteur_vue * 0.6, 0, max(hauteur - hauteur_vue, 0)))  # pieds un peu sous le centre
    return x0, y0


def dessiner(image: np.ndarray, boite, x0: int, y0: int, echelle: float, etiquette: str) -> None:
    """Ellipse aux pieds du joueur et numéro au-dessus, dans le repère de la vue agrandie."""
    x1, y1, x2, y2 = boite
    cx, bas = int(((x1 + x2) / 2 - x0) * echelle), int((y2 - y0) * echelle)
    demi = max(int((x2 - x1) * echelle * 0.9), 10)
    cv2.ellipse(image, (cx, bas), (demi, max(demi // 3, 4)), 0, 0, 360, JAUNE, 2, cv2.LINE_AA)
    haut = int((y1 - y0) * echelle)
    cv2.putText(image, etiquette, (cx - demi, haut - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, etiquette, (cx - demi, haut - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, JAUNE, 2, cv2.LINE_AA)


def rendre(video, segments: pd.DataFrame, boites: pd.DataFrame, fps: float, sortie, c: Clips, etiquette: str) -> Path:
    """Écrit le montage d'un joueur : ses segments (colonnes debut, fin en images), recadrés ou surlignés."""
    cap = cv2.VideoCapture(str(video))
    largeur, hauteur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if c.mode == "recadre":
        lv, hv = min(c.vue_largeur_px, largeur), min(c.vue_hauteur_px, hauteur)
    else:
        lv, hv = largeur, hauteur
    lo = int(c.sortie_largeur_px)
    ho = int(round(lo * hv / lv))
    echelle = lo / lv
    fenetre = max(int(round(c.lissage_s * fps)) | 1, 3)
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    ecrivain = ouvrir_ecriture(sortie, lo - lo % 2, ho - ho % 2, fps)
    try:
        for r in segments.sort_values("debut").itertuples():
            b = boites_du_joueur(boites, int(r.debut), int(r.fin))
            centres = centres_lisses(b, fenetre) if b is not None else None
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.debut))
            for k in range(int(r.fin) - int(r.debut)):
                ok, image = cap.read()
                if not ok:
                    break
                if centres is not None and c.mode == "recadre":
                    x0, y0 = vue(centres[k], lv, hv, largeur, hauteur)
                else:
                    x0, y0 = 0, 0
                morceau = cv2.resize(image[y0 : y0 + hv, x0 : x0 + lv], (lo, ho), interpolation=cv2.INTER_AREA)
                if b is not None:
                    dessiner(morceau, b.iloc[k].to_numpy(), x0, y0, echelle, etiquette)
                ecrivain.send(np.ascontiguousarray(morceau[: ho - ho % 2, : lo - lo % 2]))
    finally:
        ecrivain.close()
        cap.release()
    return sortie
