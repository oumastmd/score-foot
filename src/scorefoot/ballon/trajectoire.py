"""Trajectoire du ballon : le chemin le plus plausible à travers les détections candidates.

Le détecteur trouve le ballon sur une partie des images seulement et fait de fausses détections (taches, plots,
ballons de réserve). Un ballon, lui, est continu : il ne saute pas de plus de `vitesse_max_m_s × durée` d'une
image à l'autre. On cherche le chemin qui cumule les meilleures confiances en respectant cette vitesse
(programmation dynamique, un chemin passant par au plus une détection par image) ; un trou de moins de
`fenetre_images` images est comblé par interpolation, un trou plus long est une rupture (avec pénalité).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scorefoot.config import Ballon


def score_noeud(conf: np.ndarray, biais: float) -> np.ndarray:
    """Log-cote de la confiance, plus un biais : une détection faible vaut mieux que rien si elle colle au chemin."""
    c = np.clip(conf, 1e-3, 1 - 1e-3)
    return np.log(c / (1 - c)) + biais


def _chemin(xy: np.ndarray, t: np.ndarray, s: np.ndarray, nb_images: int, dt: float, p: Ballon) -> list[int]:
    """Indices des candidats du meilleur chemin (programmation dynamique, un candidat par image au plus)."""
    debut_de = np.searchsorted(t, np.arange(nb_images + 1))  # candidats de l'image r : [debut_de[r], debut_de[r+1])
    meilleur, pere = np.full(len(t), -np.inf), np.full(len(t), -1)
    fin_globale, score_global = -1, -np.inf  # meilleur chemin terminant avant l'image courante
    for r in range(nb_images):
        lo, hi = debut_de[r], debut_de[r + 1]
        precedents = np.arange(debut_de[max(0, r - p.fenetre_images)], lo)
        for i in range(lo, hi):
            if fin_globale >= 0:  # reprise après une rupture, ou début du chemin si rien avant
                b, j = s[i] + score_global - p.penalite_rupture, fin_globale
            else:
                b, j = s[i], -1
            if len(precedents):
                ecart = t[i] - t[precedents]
                d = np.hypot(*(xy[precedents] - xy[i]).T)
                possible = d <= p.vitesse_max_m_s * dt * ecart + p.marge_position_m
                if possible.any():
                    cout = p.penalite_trou * (ecart - 1) + p.penalite_distance * d
                    cand = np.where(possible, meilleur[precedents] - cout, -np.inf)
                    k = int(cand.argmax())
                    if s[i] + cand[k] > b:
                        b, j = s[i] + cand[k], int(precedents[k])
            meilleur[i], pere[i] = b, j
        if hi > lo:
            k = lo + int(meilleur[lo:hi].argmax())
            if meilleur[k] > score_global:
                score_global, fin_globale = meilleur[k], k
    chemin, i = [], int(meilleur.argmax())
    while i >= 0:
        chemin.append(i)
        i = int(pere[i])
    return chemin[::-1]


def suivre(candidats: pd.DataFrame, fps: float, pas: int, p: Ballon) -> pd.DataFrame:
    """Chemin du ballon. `candidats` : frame, X_m, Y_m, conf (une ligne par détection, images espacées de `pas`).

    Renvoie frame, X_m, Y_m, conf, interpole (True pour une position comblée entre deux détections).
    """
    cols = ["frame", "X_m", "Y_m", "conf", "interpole"]
    if candidats.empty:
        return pd.DataFrame(columns=cols)
    c = candidats.sort_values("frame").reset_index(drop=True)
    images = np.arange(c.frame.min(), c.frame.max() + 1, pas)  # grille régulière : les images sans détection comptent
    t = ((c.frame - c.frame.min()) // pas).to_numpy()
    xy = c[["X_m", "Y_m"]].to_numpy()
    dt = pas / fps
    chemin = _chemin(xy, t, score_noeud(c.conf.to_numpy(), p.biais_noeud), len(images), dt, p)
    sortie = []
    for a, b in zip(chemin[:-1], chemin[1:], strict=True):
        sortie.append((int(c.frame[a]), xy[a, 0], xy[a, 1], float(c.conf[a]), False))
        ecart = int(t[b] - t[a])
        portee = p.vitesse_max_m_s * dt * ecart + p.marge_position_m
        if 1 < ecart <= p.fenetre_images and np.hypot(*(xy[b] - xy[a])) <= portee:  # trou comblé, pas une rupture
            for k in range(1, ecart):
                f = k / ecart
                sortie.append((int(images[t[a] + k]), *(xy[a] + f * (xy[b] - xy[a])), 0.0, True))
    z = chemin[-1]
    sortie.append((int(c.frame[z]), xy[z, 0], xy[z, 1], float(c.conf[z]), False))
    return pd.DataFrame(sortie, columns=cols)
