"""Suivi temporel du ballon : le chemin continu parmi des détections candidates."""

import numpy as np
import pandas as pd

from scorefoot.ballon.trajectoire import score_noeud, suivre
from scorefoot.config import charger_config

FPS, PAS = 25.0, 2
P = charger_config().ballon


def trajectoire_vraie(n=100):
    """Ballon qui roule à 8 m/s en ligne droite (0,32 m par image traitée)."""
    f = np.arange(0, n * PAS, PAS)
    return pd.DataFrame({"frame": f, "X_m": 10 + 0.32 * np.arange(n), "Y_m": 30.0})


def test_le_ballon_continu_est_retrouve_parmi_de_fausses_detections():
    rng = np.random.default_rng(0)
    v = trajectoire_vraie()
    vrais = v.assign(conf=rng.uniform(0.1, 0.4, len(v)))  # détection faible mais cohérente
    vrais = vrais.iloc[rng.random(len(v)) < 0.7]  # manquée une image sur trois
    faux = pd.DataFrame({"frame": rng.choice(v.frame, 300), "X_m": rng.uniform(0, 105, 300),
                         "Y_m": rng.uniform(0, 68, 300), "conf": rng.uniform(0.1, 0.5, 300)})  # fmt: skip
    chemin = suivre(pd.concat([vrais, faux], ignore_index=True), FPS, PAS, P)
    m = v.merge(chemin, on="frame", suffixes=("", "_c"))
    assert len(m) >= 0.9 * len(v)  # trous comblés par interpolation
    assert (np.hypot(m.X_m - m.X_m_c, m.Y_m - m.Y_m_c) < 1.0).mean() > 0.95


def test_trou_comble_par_interpolation_et_marque():
    v = trajectoire_vraie(30)
    cand = v[~v.frame.between(20, 30)].assign(conf=0.5)  # 6 images traitées sans détection (20 à 30)
    chemin = suivre(cand, FPS, PAS, P)
    comblees = chemin[chemin.interpole]
    assert sorted(comblees.frame) == [20, 22, 24, 26, 28, 30]
    assert np.allclose(comblees.Y_m, 30.0) and (comblees.X_m.diff().dropna() > 0).all()


def test_un_saut_impossible_est_une_rupture_sans_interpolation():
    a = pd.DataFrame({"frame": [0, 2, 4], "X_m": [10.0, 10.3, 10.6], "Y_m": 30.0, "conf": 0.6})
    b = pd.DataFrame({"frame": [6, 8, 10], "X_m": [90.0, 90.3, 90.6], "Y_m": 30.0, "conf": 0.6})  # 80 m en 0,08 s
    chemin = suivre(pd.concat([a, b], ignore_index=True), FPS, PAS, P)
    assert not chemin.interpole.any() and len(chemin) == 6


def test_aucun_candidat():
    assert suivre(pd.DataFrame(columns=["frame", "X_m", "Y_m", "conf"]), FPS, PAS, P).empty


def test_score_croissant_avec_la_confiance():
    s = score_noeud(np.array([0.05, 0.3, 0.9]), 3.0)
    assert (np.diff(s) > 0).all() and s[0] > 0  # même 0,05 reste positif avec le biais
