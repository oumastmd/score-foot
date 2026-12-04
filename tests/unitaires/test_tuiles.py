"""Détection par tuiles et suppression des non-maxima."""

import numpy as np
import pandas as pd

from scorefoot.detection.tuiles import detecter_par_tuiles, nms, positions_tuiles


def test_positions_tuiles_couvrent_toute_l_image():
    assert positions_tuiles(4096, 1088, 128) == [0, 960, 1920, 2880, 3008]
    assert positions_tuiles(1080, 1088, 128) == [0]  # tuile plus grande que l'image


def test_nms_garde_la_meilleure_de_deux_boites_qui_se_recouvrent():
    boites = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=float)
    gardees = nms(boites, np.array([0.6, 0.9, 0.5]), 0.5)
    assert sorted(gardees.tolist()) == [1, 2]


def faux_detecteur(joueurs):
    """Renvoie les joueurs entièrement visibles dans la tuile, en coordonnées de la tuile."""

    def detecter(tuile):
        x0, y0 = tuile[0, 0, 0], tuile[0, 0, 1]  # la position de la tuile est codée dans le pixel (0, 0)
        h, w = tuile.shape[:2]
        lignes = [
            (x1 - x0, y1 - y0, x2 - x0, y2 - y0, 0.9, 0)
            for x1, y1, x2, y2 in joueurs
            if x1 >= x0 and x2 <= x0 + w and y1 >= y0 and y2 <= y0 + h
        ]
        return pd.DataFrame(lignes, columns=["x1", "y1", "x2", "y2", "conf", "classe"])

    return detecter


def test_detecter_par_tuiles_retrouve_chaque_joueur_une_seule_fois():
    largeur, hauteur, tuile = 1000, 300, 400
    image = np.zeros((hauteur, largeur, 3), np.int64)
    for y0 in positions_tuiles(hauteur, tuile, 100):
        for x0 in positions_tuiles(largeur, tuile, 100):
            image[y0, x0] = [x0, y0, 0]
    # Un joueur à cheval sur deux tuiles (vu dans les deux), un autre dans une seule.
    joueurs = [(290, 100, 310, 150), (800, 100, 820, 150)]
    un_par_un = faux_detecteur(joueurs)
    d = detecter_par_tuiles(image, lambda lot: [un_par_un(t) for t in lot], tuile, 100)
    assert len(d) == 2
    np.testing.assert_allclose(d.sort_values("x1")[["x1", "y1", "x2", "y2"]].to_numpy(), joueurs)


def faux_detecteur_tronque(joueurs):
    """Comme un vrai détecteur : un joueur coupé par le bord de la tuile y est vu avec une boîte tronquée."""

    def detecter(tuile):
        x0, y0 = tuile[0, 0, 0], tuile[0, 0, 1]
        h, w = tuile.shape[:2]
        lignes = []
        for x1, y1, x2, y2 in joueurs:
            a1, b1, a2, b2 = max(x1, x0), max(y1, y0), min(x2, x0 + w), min(y2, y0 + h)
            if a2 > a1 and b2 > b1:
                lignes.append((a1 - x0, b1 - y0, a2 - x0, b2 - y0, 0.9, 0))
        return pd.DataFrame(lignes, columns=["x1", "y1", "x2", "y2", "conf", "classe"])

    return detecter


def test_boite_tronquee_au_bord_d_une_tuile_ignoree():
    largeur, hauteur, tuile = 1000, 300, 400
    image = np.zeros((hauteur, largeur, 3), np.int64)
    for y0 in positions_tuiles(hauteur, tuile, 100):
        for x0 in positions_tuiles(largeur, tuile, 100):
            image[y0, x0] = [x0, y0, 0]
    # Joueur de 40 px à cheval sur le bord droit de la première tuile (x = 400) :
    # la première tuile n'en voit que 20 px, la deuxième (qui commence à 300) le voit en entier.
    joueurs = [(380, 100, 420, 200)]
    un_par_un = faux_detecteur_tronque(joueurs)
    d = detecter_par_tuiles(image, lambda lot: [un_par_un(t) for t in lot], tuile, 100)
    assert len(d) == 1
    np.testing.assert_allclose(d[["x1", "y1", "x2", "y2"]].to_numpy(), joueurs)
