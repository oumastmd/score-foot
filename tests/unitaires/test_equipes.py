"""Couleur des maillots et classement en équipes, gardiens et arbitres."""

import cv2
import numpy as np
import pandas as pd
import pytest

from scorefoot.equipes.classement import classer, kmeans, purete
from scorefoot.equipes.couleur import couleur_maillot

PELOUSE = (40, 140, 40)  # BGR
BLEU = (200, 100, 30)


def lab_de(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


# ---------------------------------------------------------------- couleur d'un maillot


def image_avec_joueur(couleur, boite=(100, 50, 120, 100)):
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = PELOUSE
    x1, y1, x2, y2 = boite
    img[y1:y2, x1:x2] = couleur
    return img


def test_couleur_maillot_bleu_sur_pelouse(cfg):
    # La boîte déborde sur la pelouse : la pelouse doit être retirée.
    c = couleur_maillot(image_avec_joueur(BLEU), 95, 50, 125, 100, cfg.equipes)
    np.testing.assert_allclose(c, lab_de(BLEU), atol=1)


def test_couleur_maillot_boite_trop_petite(cfg):
    assert couleur_maillot(image_avec_joueur(BLEU), 100, 50, 104, 54, cfg.equipes) is None


def test_couleur_maillot_que_de_la_pelouse(cfg):
    assert couleur_maillot(image_avec_joueur(PELOUSE), 100, 50, 120, 100, cfg.equipes) is None


# ---------------------------------------------------------------- K-means


def test_kmeans_separe_deux_groupes():
    rng = np.random.default_rng(1)
    X = np.r_[rng.normal(0, 1, (30, 3)), rng.normal(20, 1, (30, 3))]
    centres = kmeans(X, np.ones(60))
    assert sorted(np.round(centres.mean(axis=1) / 20)) == [0, 1]


# ---------------------------------------------------------------- classement

# Couleurs Lab mesurées sur le clip 117093 (médiane, écart typique par canal).
COULEURS = {
    "bleu": ([116, 135, 88], [20, 2, 5]),
    "blanc": ([194, 129, 117], [35, 1, 8]),
    "noir": ([47, 134, 110], [5, 1, 2]),
    "jaune": ([128, 121, 173], [5, 2, 3]),
    "rouge": ([145, 178, 152], [5, 2, 3]),
}


def scene(gardien_a_x=6.0):
    """22 joueurs, 1 arbitre central, 1 arbitre assistant ; 50 images chacun."""
    rng = np.random.default_rng(0)
    pistes = []  # (track_id, couleur, X, Y)
    for i in range(10):
        pistes.append((i + 1, "bleu", 20 + 3 * i, 12 + 4.5 * i))
        pistes.append((i + 11, "blanc", 55 + 3 * i, 12 + 4.5 * i))
    pistes += [(21, "jaune", gardien_a_x, 34), (22, "rouge", 99, 34), (23, "noir", 52, 30), (24, "noir", 60, 67.5)]
    couleurs, pred = [], []
    for tid, nom, X, Y in pistes:
        centre, ecart = COULEURS[nom]
        base = rng.normal(centre, ecart)  # chaque joueur a sa nuance
        for f in range(50):
            couleurs.append((f, tid, *(base + rng.normal(0, 1, 3))))
            pred.append((f, tid, X + rng.normal(0, 0.3), Y + rng.normal(0, 0.3)))
    return (
        pd.DataFrame(couleurs, columns=["frame", "track_id", "L", "a", "b"]),
        pd.DataFrame(pred, columns=["frame", "track_id", "X_m", "Y_m"]),
    )


def test_classer_equipes_gardiens_arbitres(cfg):
    couleurs, pred = scene()
    pistes = classer(couleurs, pred, cfg)
    assert set(pistes.index[(pistes.equipe == "A") & (pistes.role == "joueur")]) == set(range(1, 11))
    assert set(pistes.index[(pistes.equipe == "B") & (pistes.role == "joueur")]) == set(range(11, 21))
    assert pistes.loc[21, ["equipe", "role"]].tolist() == ["A", "gardien"]
    assert pistes.loc[22, ["equipe", "role"]].tolist() == ["B", "gardien"]
    assert pistes.loc[23, "role"] == "arbitre"
    assert pistes.loc[24, "role"] == "arbitre_assistant"


def test_classer_gardien_sorti_de_sa_surface(cfg):
    """Un gardien à 25 m de son but reste le cas à part le plus proche de ce but."""
    pistes = classer(*scene(gardien_a_x=25.0), cfg)
    assert pistes.loc[21, ["equipe", "role"]].tolist() == ["A", "gardien"]


def test_classer_equipe_a_est_a_gauche(cfg):
    couleurs, pred = scene()
    # On échange les positions des deux équipes : les bleus passent à droite.
    pred = pred.assign(X_m=np.where(pred.track_id <= 20, 105 - pred.X_m, pred.X_m))
    pistes = classer(couleurs, pred, cfg)
    assert (pistes.loc[11:20, "equipe"] == "A").all()


def test_purete_parfaite_sans_echange(cfg):
    couleurs, pred = scene()
    pistes = classer(couleurs, pred, cfg)
    p = purete(couleurs, pistes, pistes.attrs["stats"])
    assert p.min() == pytest.approx(1.0)


@pytest.mark.xfail(
    strict=True,
    reason="Fragilité connue, phase 4 (docs/10-plan-refonte.md) : quand une équipe est très homogène, "
    "un joueur dont la nuance s'écarte d'environ 10 unités de teinte est classé arbitre.",
)
def test_classer_joueur_a_nuance_un_peu_differente(cfg):
    couleurs, pred = scene()
    # Équipe bleue très homogène, sauf le joueur 3 (maillot plus vif : a +10, b -10).
    bleus = couleurs.track_id <= 10
    couleurs.loc[bleus, ["L", "a", "b"]] = [116.0, 135.0, 88.0]
    couleurs.loc[couleurs.track_id == 3, ["a", "b"]] = [145.0, 78.0]
    pistes = classer(couleurs, pred, cfg)
    assert pistes.loc[3, ["equipe", "role"]].tolist() == ["A", "joueur"]
