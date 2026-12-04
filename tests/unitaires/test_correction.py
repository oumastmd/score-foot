"""Correction du suivi : découpe aux échanges d'identifiant et recollage."""

import numpy as np
import pandas as pd

from scorefoot.suivi.correction import (
    appliquer,
    decouper,
    point_de_bascule,
    recoller,
    renumeroter,
    resumer_morceaux,
)

FPS = 25.0

# ---------------------------------------------------------------- point de bascule


def test_point_de_bascule_positif_vers_negatif():
    s = np.r_[np.full(50, 1.0), np.full(50, -1.0)]
    assert point_de_bascule(s, centre=45, demi_fenetre=12, signe=+1) == 50


def test_point_de_bascule_negatif_vers_positif():
    s = np.r_[np.full(30, -1.0), np.full(70, 2.0)]
    assert point_de_bascule(s, centre=34, demi_fenetre=12, signe=-1) == 30


# ---------------------------------------------------------------- découpe


def une_piste(scores, tid=5):
    n = len(scores)
    pred = pd.DataFrame({"frame": np.arange(n), "track_id": tid, "X_m": 50.0, "Y_m": 30.0})
    sc = pd.DataFrame({"frame": np.arange(n), "track_id": tid, "score": scores})
    pistes = pd.DataFrame({"equipe": ["A"], "role": ["joueur"]}, index=pd.Index([tid], name="track_id"))
    return pred, sc, pistes


def test_decoupe_sur_bascule_nette(cfg):
    pred, sc, pistes = une_piste(np.r_[np.full(100, 3.0), np.full(100, -4.5)])
    pred, coupes = decouper(pred, sc, pistes, FPS, cfg.correction)
    assert len(coupes) == 1 and coupes[0]["de_image"] == 100
    assert set(pred.morceau) == {500, 501}
    assert (pred[pred.frame < 100].morceau == 500).all()


def test_pas_de_decoupe_sur_bascule_faible(cfg):
    """Un maillot blanc à l'ombre : marge 2,5 < 3,5, on ne coupe pas."""
    pred, sc, pistes = une_piste(np.r_[np.full(100, 3.0), np.full(100, -2.5)])
    _, coupes = decouper(pred, sc, pistes, FPS, cfg.correction)
    assert coupes == []


def test_pas_de_decoupe_sur_bascule_breve(cfg):
    """Moins d'une seconde du côté adverse : chevauchement, pas un échange."""
    pred, sc, pistes = une_piste(np.r_[np.full(100, 3.0), np.full(15, -5.0), np.full(100, 3.0)])
    _, coupes = decouper(pred, sc, pistes, FPS, cfg.correction)
    assert coupes == []


# ---------------------------------------------------------------- recollage


def morceaux(*lignes):
    colonnes = ["morceau", "track_id", "role", "equipe", "debut", "fin", "X0", "Y0", "X1", "Y1"]
    return pd.DataFrame(lignes, columns=colonnes).set_index("morceau")


def test_recolle_morceaux_consecutifs_meme_equipe_meme_endroit(cfg):
    m = morceaux(
        (100, 1, "joueur", "A", 0, 100, 0, 0, 30, 30),
        (200, 2, "joueur", "A", 105, 300, 31, 30, 60, 30),
    )
    chaine_de, suivant = recoller(m, FPS, cfg.correction)
    assert suivant == {100: 200}
    assert chaine_de[200] == 100


def test_ne_recolle_pas_trop_loin_ni_autre_equipe(cfg):
    m = morceaux(
        (100, 1, "joueur", "A", 0, 100, 0, 0, 30, 30),
        (200, 2, "joueur", "A", 105, 300, 60, 30, 60, 30),  # 30 m en 0,2 s : impossible
        (300, 3, "joueur", "B", 105, 300, 30.5, 30, 60, 30),  # même endroit, autre équipe
        (400, 4, "joueur", "A", 300, 400, 30, 30, 60, 30),  # 8 s plus tard : trop tard
    )
    _, suivant = recoller(m, FPS, cfg.correction)
    assert suivant == {}


def test_recollage_echange_entre_adversaires(cfg):
    """Deux joueurs se croisent et échangent leurs identifiants : chacun retrouve sa suite."""
    m = morceaux(
        (100, 1, "joueur", "A", 0, 99, 0, 0, 40, 30),
        (101, 1, "joueur", "B", 100, 200, 41, 30, 70, 30),
        (200, 2, "joueur", "B", 0, 99, 0, 0, 41, 30),
        (201, 2, "joueur", "A", 100, 200, 40, 30, 10, 30),
    )
    _, suivant = recoller(m, FPS, cfg.correction)
    assert suivant == {100: 201, 200: 101}


# ---------------------------------------------------------------- application


def test_appliquer_et_renumeroter(cfg):
    pred = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3, 0, 1, 2],
            "track_id": [1, 1, 2, 2, 9, 9, 9],
            "morceau": [100, 100, 200, 200, 900, 900, 900],
            "X_m": 30.0,
            "Y_m": 30.0,
            "score": 1.0,
        }
    )
    pistes = pd.DataFrame(
        {"equipe": ["A", "A", "arbitre"], "role": ["joueur", "joueur", "arbitre"]},
        index=pd.Index([1, 2, 9], name="track_id"),
    )
    m = resumer_morceaux(pred, pistes, n_bord=1)
    chaine_de, suivant = recoller(m, FPS, cfg.correction)
    corrige, equipes = renumeroter(appliquer(pred, m, chaine_de, suivant), m, chaine_de)
    assert suivant == {100: 200}
    assert sorted(corrige.track_id.unique()) == [1]  # un seul joueur, arbitre retiré
    assert corrige.frame.tolist() == [0, 1, 2, 3]
    assert equipes.loc[1, "equipe"] == "A"
