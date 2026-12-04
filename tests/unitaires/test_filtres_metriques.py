"""Filtres de position et mesures de précision."""

import numpy as np
import pandas as pd
import pytest

from scorefoot.evaluation.metriques import appariements, evaluer, iou
from scorefoot.suivi.filtres import filtrer_pistes, sur_terrain

# ---------------------------------------------------------------- filtres


def test_sur_terrain_marge():
    points = np.array([[52.5, 34.0], [-5.0, 34.0], [-7.0, 34.0], [52.5, 73.0], [110.9, 0.0]])
    np.testing.assert_array_equal(sur_terrain(points, 105, 68, 6.0), [True, True, False, True, True])


def piste(track_id, xs, ys):
    return pd.DataFrame({"frame": np.arange(len(xs)), "track_id": track_id, "X_m": xs, "Y_m": ys})


def test_filtrer_pistes_garde_joueur_ecarte_banc_et_trajectoire_courte(cfg):
    fps, s = 25, cfg.suivi
    joueur = piste(1, np.full(50, 50.0), np.full(50, 30.0))
    # Touche : 10 images sur 50 à 3 m dehors (80 % du temps sur le terrain).
    touche = piste(2, np.full(50, 40.0), np.r_[np.full(40, 60.0), np.full(10, 71.0)])
    banc = piste(3, np.full(50, 52.0), np.full(50, 70.0))  # toujours 2 m dehors
    eclair = piste(4, np.full(10, 50.0), np.full(10, 30.0))  # 0,4 s seulement
    pred, _ = filtrer_pistes(
        pd.concat([joueur, touche, banc, eclair]),
        fps,
        cfg.terrain.longueur_m,
        cfg.terrain.largeur_m,
        s.pistes_duree_min_s,
        s.pistes_part_min_terrain,
        s.pistes_marge_stricte_m,
    )
    gardees = set(pred[pred.garde].track_id)
    assert gardees == {1, 2}


# ---------------------------------------------------------------- IoU et appariement


def test_iou_cas_connus():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou(a, b), [[1.0, 50 / 150, 0.0]])


def test_appariements_optimal_et_seuil():
    gt = np.array([[0, 0, 10, 10], [100, 100, 110, 110]])
    pred = np.array([[101, 100, 111, 110], [1, 0, 11, 10], [300, 300, 310, 310]])
    assert sorted(appariements(gt, pred, 0.5)) == [(0, 1), (1, 0)]
    assert appariements(gt, np.zeros((0, 4)), 0.5) == []


# ---------------------------------------------------------------- évaluation du suivi


def boites(frame, ids, decalage=0.0):
    """Joueur i dans une boîte fixe à x = 50·i, éventuellement décalée."""
    return [(frame, tid, 50.0 * i + decalage, 0.0, 50.0 * i + 20 + decalage, 40.0) for i, tid in enumerate(ids)]


def tableau(lignes):
    return pd.DataFrame(lignes, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


def test_evaluer_suivi_parfait():
    frames = range(10)
    gt = tableau([b for f in frames for b in boites(f, [1, 2, 3])])
    pred = tableau([b for f in frames for b in boites(f, [7, 8, 9], decalage=1.0)])
    m = evaluer(gt, pred, frames)
    assert m["rappel_detection"] == 1.0
    assert m["rappel_identite_IDR"] == 1.0
    assert m["IDF1_toutes_personnes"] == 1.0
    assert m["changements_identifiant"] == 0
    assert m["personnes_en_trop_par_image"] == 0.0


def test_evaluer_echange_d_identifiant_et_personne_en_trop():
    frames = range(10)
    gt = tableau([b for f in frames for b in boites(f, [1, 2])])
    # À partir de l'image 6, les identifiants 7 et 8 sont échangés ; une personne en trop sur chaque image.
    pred = tableau(
        [b for f in frames for b in boites(f, [7, 8] if f < 6 else [8, 7])]
        + [(f, 99, 500.0, 0.0, 520.0, 40.0) for f in frames]
    )
    m = evaluer(gt, pred, frames)
    assert m["rappel_detection"] == 1.0
    assert m["changements_identifiant"] == 2  # chaque joueur change une fois
    assert m["identifiants_par_joueur_moyenne"] == 2.0
    assert m["rappel_identite_IDR"] == pytest.approx(12 / 20)  # 6 images bonnes sur 10, pour 2 joueurs
    assert m["personnes_en_trop_par_image"] == 1.0
    assert m["IDF1_toutes_personnes"] == pytest.approx(2 * 12 / (20 + 30))
