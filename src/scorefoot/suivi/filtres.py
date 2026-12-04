"""Filtres de position : garder les personnes sur le terrain, écarter public, banc et staff."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sur_terrain(metres: np.ndarray, longueur: float, largeur: float, marge: float) -> np.ndarray:
    """Masque des points (en mètres) à moins de `marge` mètres des lignes du terrain."""
    return (
        (metres[:, 0] >= -marge)
        & (metres[:, 0] <= longueur + marge)
        & (metres[:, 1] >= -marge)
        & (metres[:, 1] <= largeur + marge)
    )


def filtrer_pistes(
    pred: pd.DataFrame,
    fps: float,
    longueur: float,
    largeur: float,
    duree_min_s: float,
    part_min_sur_terrain: float,
    marge_stricte: float,
):
    """Garde une trajectoire si elle dure assez longtemps et reste surtout sur le terrain.

    Au fond du terrain, 1 pixel vaut environ 0,5 m en profondeur : un filtre image par
    image ne distingue pas un joueur sur la ligne d'un remplaçant assis 1 m derrière.
    Sur toute la trajectoire, la différence est nette : le banc reste dehors, alors
    qu'un joueur ne sort que pour une touche ou un corner.

    Renvoie `pred` avec une colonne booléenne `garde`, et les statistiques par trajectoire.
    """
    m = marge_stricte
    dedans = (pred.X_m >= -m) & (pred.X_m <= longueur + m) & (pred.Y_m >= -m) & (pred.Y_m <= largeur + m)
    stats = pred.assign(dedans=dedans).groupby("track_id").agg(n=("frame", "size"), part=("dedans", "mean"))
    garde = stats[(stats.n >= duree_min_s * fps) & (stats.part >= part_min_sur_terrain)].index
    return pred.assign(garde=pred.track_id.isin(garde)), stats
