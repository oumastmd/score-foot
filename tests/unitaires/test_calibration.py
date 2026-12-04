"""Calibration pixels ↔ mètres."""

import json

import numpy as np
import pytest

from scorefoot.geometrie.calibration import Calibration


def grille(longueur=105.0, largeur=68.0):
    """Points d'un terrain projeté par une transformation connue (échelle 10 px/m, décalage)."""
    X, Y = np.meshgrid(np.linspace(0, longueur, 8), np.linspace(0, largeur, 6))
    terrain = np.c_[X.ravel(), Y.ravel()]
    image = terrain * 10 + np.array([100.0, 50.0])
    return image, terrain


def test_pixels_vers_metres_transformation_connue():
    image, terrain = grille()
    calib = Calibration(image, terrain)
    points = np.array([[52.5, 34.0], [10.0, 60.0], [100.0, 5.0]])
    np.testing.assert_allclose(calib.vers_metres(points * 10 + [100, 50]), points, atol=1e-6)


def test_aller_retour_pixels_metres_pixels():
    image, terrain = grille()
    calib = Calibration(image, terrain)
    pixels = np.array([[300.0, 200.0], [900.0, 600.0], [1100.0, 700.0]])
    np.testing.assert_allclose(calib.vers_pixels(calib.vers_metres(pixels)), pixels, atol=1.0)


def test_erreur_validation_croisee_faible_si_transformation_lisse():
    calib = Calibration(*grille())
    moyenne, maximum = calib.erreur_validation_croisee()
    assert moyenne < 0.01 and maximum < 0.05


def test_contour_terrain_aux_coins():
    calib = Calibration(*grille())
    contour = calib.contour_terrain(105.0, 68.0)
    assert contour.dtype == np.int32  # conversion par troncature : à 1 px près
    for coin in [(100, 50), (1150, 50), (100, 730), (1150, 730)]:
        assert np.abs(contour - coin).max(axis=1).min() <= 1, coin


def test_lecture_fichier_points_cles(tmp_path):
    image, terrain = grille()
    chemin = tmp_path / "kp.json"
    json.dump({"(%s, %s)" % (x, y): [u, v] for (x, y), (u, v) in zip(terrain, image, strict=True)}, open(chemin, "w"))
    calib = Calibration.depuis_points_cles(chemin)
    assert calib.vers_metres(np.array([[625.0, 390.0]]))[0] == pytest.approx([52.5, 34.0], abs=1e-6)
