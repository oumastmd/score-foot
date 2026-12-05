"""Positions terrain lissées et vitesses des trajectoires.

Le point au sol d'une boîte tremble d'une image à l'autre (boîte qui change de taille quand un
joueur est masqué, 1 pixel vaut environ 0,5 m au fond du terrain). Sans lissage, la distance
parcourue est surestimée de moitié (154 % de celle des annotations sur les 5 extraits de
référence, 5 décembre 2026). Une médiane glissante retire les sauts isolés, puis une moyenne
glissante retire le tremblement : distance ramenée à 101 %, erreur de position inchangée.

Un trou dans une trajectoire (joueur masqué puis retrouvé, morceaux recollés) coupe le lissage :
on ne mélange pas des positions séparées de plus de `trou_max` images.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def segments(df: pd.DataFrame, trou_max: int) -> pd.Series:
    """Numéro de segment continu de chaque ligne (même trajectoire, sans trou de plus de `trou_max` images).

    `df` doit être trié par trajectoire puis par image.
    """
    nouveau = (df.track_id != df.track_id.shift()) | (df.frame.diff() > trou_max + 1)
    return nouveau.cumsum()


def lisser_serie(valeurs: np.ndarray, fenetre: int) -> np.ndarray:
    """Médiane puis moyenne glissantes centrées, sans biais aux bords.

    Chaque bout est prolongé par symétrie centrale (2·x0 − x_k) : un mouvement rectiligne
    reste rectiligne jusqu'au bord, au lieu d'être tiré vers l'intérieur.
    """
    n = len(valeurs)
    marge = min(2 * (fenetre // 2), n - 1)  # deux filtres de suite : il faut deux demi-fenêtres de chaque côté
    if fenetre < 2 or marge < 1:
        return valeurs.astype(float)
    debut = 2 * valeurs[0] - valeurs[marge:0:-1]
    fin = 2 * valeurs[-1] - valeurs[-2 : -marge - 2 : -1]
    s = pd.Series(np.concatenate([debut, valeurs, fin])).rolling(fenetre, center=True, min_periods=1).median()
    s = s.rolling(fenetre, center=True, min_periods=1).mean()
    return s.to_numpy()[marge : marge + n]


def lisser_positions(df: pd.DataFrame, fenetre: int, trou_max: int) -> pd.DataFrame:
    """Ajoute X_lisse et Y_lisse : médiane puis moyenne glissantes centrées sur `fenetre` images.

    Les colonnes X_m et Y_m d'origine ne changent pas. Une fenêtre de 1 ne lisse rien.
    """
    p = df.sort_values(["track_id", "frame"])
    seg = segments(p, trou_max)
    for c, sortie in (("X_m", "X_lisse"), ("Y_m", "Y_lisse")):
        p = p.assign(**{sortie: p.groupby(seg)[c].transform(lambda s: lisser_serie(s.to_numpy(), fenetre))})
    return p.reindex(df.index)


def vitesses(df: pd.DataFrame, fps: float, demi_fenetre: int, trou_max: int) -> pd.Series:
    """Vitesse (m/s) sur les positions lissées : écart entre `demi_fenetre` images avant et après.

    Aux bords d'un segment, on prend ce qui existe (différence décentrée). NaN pour un
    segment d'une seule image.
    """
    p = df.sort_values(["track_id", "frame"])
    g = p.groupby(segments(p, trou_max))
    apres = {c: g[c].shift(-demi_fenetre).fillna(g[c].transform("last")) for c in ("X_lisse", "Y_lisse", "frame")}
    avant = {c: g[c].shift(demi_fenetre).fillna(g[c].transform("first")) for c in ("X_lisse", "Y_lisse", "frame")}
    dt = (apres["frame"] - avant["frame"]) / fps
    d = np.hypot(apres["X_lisse"] - avant["X_lisse"], apres["Y_lisse"] - avant["Y_lisse"])
    return (d / dt.where(dt > 0)).reindex(df.index)


def ajouter_lissage(df: pd.DataFrame, fps: float, fenetre: int, vitesse_fenetre_s: float) -> pd.DataFrame:
    """X_lisse, Y_lisse et vitesse_m_s, avec un trou maximal égal à la fenêtre de lissage."""
    p = lisser_positions(df, fenetre, trou_max=fenetre)
    demi = max(1, int(round(vitesse_fenetre_s * fps / 2)))
    return p.assign(vitesse_m_s=vitesses(p, fps, demi, trou_max=fenetre))
