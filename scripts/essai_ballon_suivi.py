# ruff: noqa: E501
"""Mesure du suivi temporel du ballon aux images des actions annotées, contre la détection seule.

    .venv/bin/python scripts/essai_ballon_suivi.py 117093
"""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from scorefoot.actions.alignement import LARGEUR_M, LONGUEUR_M, aligner, ballon_aux_images
from scorefoot.ballon.trajectoire import suivre
from scorefoot.config import RACINE, charger_config

PAS, FPS = 2, 25.0


def candidats(sequence: str, p) -> pd.DataFrame:
    c = pd.read_parquet(RACINE / f"data/output/ballon_essai/{sequence}_candidats.parquet")
    m = p.marge_terrain_m
    dans = c.X_m.between(-m, LONGUEUR_M + m) & c.Y_m.between(-m, LARGEUR_M + m)
    return c[dans & (c.conf >= p.confiance_min)][["frame", "X_m", "Y_m", "conf"]]


def evaluer(c: pd.DataFrame, chemin: pd.DataFrame, e: pd.DataFrame, attendu: np.ndarray, lo: int, hi: int):
    pris = (e.image_clip >= lo) & (e.image_clip < hi)
    e, attendu = e[pris].reset_index(drop=True), attendu[pris.to_numpy()]
    n = len(e)
    base = {(th, R): 0 for th in (0.05, 0.2, 0.3) for R in (3, 6)}
    suivi = {3: 0, 6: 0}
    couvert = 0
    par_image = {f: g for f, g in c.groupby("frame")}
    chemin = chemin.set_index("frame")
    for i, f0 in enumerate(e.image_clip):
        f = int(round(f0 / PAS) * PAS)
        g = par_image.get(f)
        for th in (0.05, 0.2, 0.3):
            if g is not None and (g.conf >= th).any():
                best = g.loc[g.conf.idxmax()]  # le candidat le plus confiant
                if best.conf >= th:
                    d = np.hypot(best.X_m - attendu[i, 0], best.Y_m - attendu[i, 1])
                    for R in (3, 6):
                        base[th, R] += int(d <= R)
        if f in chemin.index:
            couvert += 1
            d = np.hypot(chemin.X_m[f] - attendu[i, 0], chemin.Y_m[f] - attendu[i, 1])
            for R in (3, 6):
                suivi[R] += int(d <= R)
    return n, base, suivi, couvert


def main(sequence: str) -> None:
    cfg = charger_config()
    al, e, _, _ = aligner(sequence)
    e = e[(e.label != "OUT") & (e.image_clip < 2998)].reset_index(drop=True)
    attendu = ballon_aux_images(sequence, al.mi_temps, e.frame.to_numpy())
    variantes = {"défaut": cfg.ballon}
    for nom, kw in (("biais 2", {"biais_noeud": 2.0}), ("biais 4", {"biais_noeud": 4.0}), ("rupture 3", {"penalite_rupture": 3.0}),
                    ("rupture 10", {"penalite_rupture": 10.0}), ("vitesse 25 m/s", {"vitesse_max_m_s": 25.0})):  # fmt: skip
        variantes[nom] = replace(cfg.ballon, **kw)
    for nom, p in variantes.items():
        c = candidats(sequence, p)
        chemin = suivre(c, FPS, PAS, p)
        for libelle, lo, hi in (("1re moitié (0–60 s)", 0, 1500), ("2e moitié (60–120 s)", 1500, 3000)):
            n, base, suivi, couvert = evaluer(c, chemin, e, attendu, lo, hi)
            ligne = "%-16s %-22s %2d actions | suivi : couvert %3d %%, à 3 m %3d %%, à 6 m %3d %%" % (
                nom, libelle, n, 100 * couvert / n, 100 * suivi[3] / n, 100 * suivi[6] / n)  # fmt: skip
            if nom == "défaut":
                ligne += " | meilleur candidat seul (conf ≥ 0,05 / 0,2 / 0,3) à 3 m : %d / %d / %d %%" % tuple(
                    100 * base[th, 3] / n for th in (0.05, 0.2, 0.3))  # fmt: skip
            print(ligne, flush=True)
        print("%-16s chemin : %d positions sur %d images traitées (%d interpolées)" % (
            nom, len(chemin), 3000 // PAS, int(chemin.interpole.sum())), flush=True)  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1])
