"""Conversion pixels ↔ mètres à partir des points clés du terrain."""

from __future__ import annotations

import json

import numpy as np
from scipy.interpolate import RBFInterpolator


class Calibration:
    """Conversion pixels ↔ mètres par interpolation « thin plate spline ».

    Le panorama de SoccerTrack est assemblé à partir de plusieurs caméras : une seule
    homographie ne suffit pas. La spline suit la déformation et extrapole correctement
    quelques mètres au-delà des lignes.

    `image` : points en pixels (N, 2) ; `terrain` : les mêmes points en mètres (N, 2),
    origine au coin du fond à gauche.
    """

    def __init__(self, image: np.ndarray, terrain: np.ndarray):
        self.image = np.asarray(image, dtype=float)
        self.terrain = np.asarray(terrain, dtype=float)
        self.vers_metres = RBFInterpolator(self.image, self.terrain, kernel="thin_plate_spline")
        self.vers_pixels = RBFInterpolator(self.terrain, self.image, kernel="thin_plate_spline")

    @classmethod
    def depuis_points_cles(cls, chemin) -> Calibration:
        """Lit un fichier de points clés SoccerTrack v2 : {"(x_m, y_m)": [x_px, y_px], ...}."""
        kp = json.load(open(chemin))
        terrain = np.array([[float(a) for a in k.strip("()").split(",")] for k in kp])
        image = np.array(list(kp.values()), dtype=float)
        return cls(image, terrain)

    def erreur_validation_croisee(self) -> tuple[float, float]:
        """Erreur moyenne et maximale (en mètres) quand on prédit chaque point sans l'utiliser."""
        erreurs = []
        for i in range(len(self.image)):
            garde = np.arange(len(self.image)) != i
            f = RBFInterpolator(self.image[garde], self.terrain[garde], kernel="thin_plate_spline")
            erreurs.append(np.linalg.norm(f(self.image[i : i + 1])[0] - self.terrain[i]))
        return float(np.mean(erreurs)), float(np.max(erreurs))

    def contour_terrain(self, longueur: float, largeur: float, pas: float = 1.0) -> np.ndarray:
        """Polygone des lignes de touche et de but, en pixels (int32)."""
        xs, ys = np.arange(0, longueur + pas, pas), np.arange(0, largeur + pas, pas)
        bord = np.concatenate(
            [
                np.c_[xs, np.full_like(xs, largeur)],  # touche proche de la caméra
                np.c_[np.full_like(ys, longueur), ys[::-1]],  # ligne de but droite
                np.c_[xs[::-1], np.zeros_like(xs)],  # touche du fond
                np.c_[np.zeros_like(ys), ys],  # ligne de but gauche
            ]
        )
        return self.vers_pixels(bord).astype(np.int32)
