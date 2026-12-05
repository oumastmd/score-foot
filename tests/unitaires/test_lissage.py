"""Lissage des positions terrain et vitesses."""

import numpy as np
import pandas as pd
import pytest

from scorefoot.suivi.lissage import ajouter_lissage, lisser_positions, segments, vitesses

FPS = 25.0


def piste(track_id, frames, X, Y):
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    return pd.DataFrame({"track_id": track_id, "frame": frames, "X_m": X, "Y_m": Y})


def test_mouvement_rectiligne_uniforme_inchange_et_vitesse_exacte():
    f = np.arange(50)
    df = piste(1, f, 10 + 0.2 * f, np.full(50, 30.0))  # 0,2 m par image = 5 m/s
    p = ajouter_lissage(df, FPS, fenetre=5, vitesse_fenetre_s=0.5)
    milieu = slice(5, 45)
    assert np.allclose(p.X_lisse.iloc[milieu], df.X_m.iloc[milieu])
    assert np.allclose(p.vitesse_m_s, 5.0)


def test_saut_isole_retire_par_la_mediane():
    X = np.full(30, 20.0)
    X[15] = 35.0  # point au sol aberrant sur une image
    p = lisser_positions(piste(1, np.arange(30), X, np.zeros(30)), fenetre=5, trou_max=5)
    assert p.X_lisse.max() == pytest.approx(20.0)


def test_tremblement_reduit_la_distance_parcourue():
    rng = np.random.default_rng(0)
    f = np.arange(250)
    df = piste(1, f, 50 + rng.normal(0, 0.3, 250), 30 + rng.normal(0, 0.3, 250))  # joueur immobile qui tremble
    p = lisser_positions(df, fenetre=5, trou_max=5)
    brute = np.hypot(np.diff(df.X_m), np.diff(df.Y_m)).sum()
    lissee = np.hypot(np.diff(p.X_lisse), np.diff(p.Y_lisse)).sum()
    assert lissee < 0.3 * brute


def test_un_trou_coupe_le_lissage():
    df = piste(1, list(range(10)) + list(range(40, 50)), [0.0] * 10 + [30.0] * 10, [0.0] * 20)
    assert segments(df, trou_max=5).nunique() == 2
    p = lisser_positions(df, fenetre=5, trou_max=5)
    assert (p.X_lisse.iloc[:10] == 0).all() and (p.X_lisse.iloc[10:] == 30).all()


def test_trajectoires_separees_et_ordre_conserve():
    a = piste(1, np.arange(20), np.zeros(20), np.zeros(20))
    b = piste(2, np.arange(20), np.full(20, 50.0), np.zeros(20))
    df = pd.concat([b, a], ignore_index=True)  # ordre quelconque en entrée
    p = ajouter_lissage(df, FPS, 5, 0.5)
    assert p.index.equals(df.index)
    assert (p[p.track_id == 1].X_lisse == 0).all() and (p[p.track_id == 2].X_lisse == 50).all()
    assert (p.vitesse_m_s == 0).all()


def test_fenetre_1_ne_lisse_rien_et_point_seul_sans_vitesse():
    df = piste(1, [0, 1, 2], [0.0, 3.0, 1.0], [0.0, 0.0, 0.0])
    p = lisser_positions(df, fenetre=1, trou_max=1)
    assert np.allclose(p.X_lisse, df.X_m)
    seul = lisser_positions(piste(7, [10], [5.0], [5.0]), 5, 5)
    assert np.isnan(vitesses(seul, FPS, 6, 5)).all()
