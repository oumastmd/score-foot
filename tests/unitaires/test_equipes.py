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


def test_classer_joueur_a_nuance_un_peu_differente(cfg):
    """Fragilité corrigée en phase 4.3 : un joueur un peu loin de son équipe n'est plus classé arbitre."""
    couleurs, pred = scene()
    # Équipe bleue très homogène, sauf le joueur 3 (maillot plus vif : a +10, b -10).
    bleus = couleurs.track_id <= 10
    couleurs.loc[bleus, ["L", "a", "b"]] = [116.0, 135.0, 88.0]
    couleurs.loc[couleurs.track_id == 3, ["a", "b"]] = [145.0, 78.0]
    pistes = classer(couleurs, pred, cfg)
    assert pistes.loc[3, ["equipe", "role"]].tolist() == ["A", "joueur"]


def test_classer_joueurs_a_l_ombre_restent_dans_leur_equipe(cfg):
    """Cas de 128057 : plusieurs joueurs d'une équipe, plus sombres (à l'ombre), loin de son cœur.

    Ils ne doivent pas devenir des arbitres : l'arbitre central est un seul cas à part, le plus
    éloigné des deux équipes.
    """
    couleurs, pred = scene()
    bleus = couleurs.track_id <= 10
    couleurs.loc[bleus, ["L", "a", "b"]] = [116.0, 135.0, 88.0]
    a_l_ombre = couleurs.track_id.isin([2, 5, 7, 9])
    couleurs.loc[a_l_ombre, ["L", "a", "b"]] = [80.0, 146.0, 76.0]
    pistes = classer(couleurs, pred, cfg)
    assert (pistes.loc[[2, 5, 7, 9], "equipe"] == "A").all()
    assert (pistes.loc[[2, 5, 7, 9], "role"] == "joueur").all()
    assert set(pistes.index[pistes.role == "arbitre"]) == {23}


def test_un_seul_arbitre_central_a_la_fois(cfg):
    """Deux morceaux noirs successifs sont le même arbitre ; deux noirs présents ensemble, non."""
    couleurs, pred = scene()
    # Le morceau 23 s'arrête à l'image 24, le morceau 25 (même couleur) prend la suite.
    garder = ~((couleurs.track_id == 23) & (couleurs.frame >= 25))
    suite = couleurs[(couleurs.track_id == 23) & (couleurs.frame >= 25)].assign(track_id=25)
    couleurs = pd.concat([couleurs[garder], suite], ignore_index=True)
    p23 = (pred.track_id == 23) & (pred.frame >= 25)
    pred = pd.concat([pred[~p23], pred[p23].assign(track_id=25)], ignore_index=True)
    pistes = classer(couleurs, pred, cfg)
    assert set(pistes.index[pistes.role == "arbitre"]) == {23, 25}


def test_personne_au_banc_n_est_pas_un_gardien(cfg):
    """Cas de 128057 : une personne assise hors du terrain, de la couleur du gardien, près de son camp."""
    couleurs, pred = scene()
    rouge = couleurs[couleurs.track_id == 22].assign(track_id=26)
    couleurs = pd.concat([couleurs, rouge], ignore_index=True)
    banc = pred[pred.track_id == 22].assign(track_id=26, X_m=80.0, Y_m=-0.5)
    pred = pd.concat([pred, banc], ignore_index=True)
    pistes = classer(couleurs, pred, cfg)
    assert pistes.loc[26, "role"] != "gardien"
    assert pistes.loc[22, ["equipe", "role"]].tolist() == ["B", "gardien"]


def test_ecart_couleur_par_image_tolere_l_ombre(cfg):
    """« images » et « luminosite_images » élargissent l'écart de L quand une équipe passe à l'ombre."""
    import dataclasses

    from scorefoot.equipes.classement import stats_par_image

    cfg = dataclasses.replace(cfg, equipes=dataclasses.replace(cfg.equipes, ecart_couleur="trajectoires"))
    couleurs, pred = scene()
    pistes = classer(couleurs, pred, cfg)
    # La moitié des images des bleus à l'ombre (L − 40), même teinte.
    ombre = (couleurs.track_id <= 10) & (couleurs.frame % 2 == 0)
    couleurs.loc[ombre, "L"] -= 40
    stats = {
        e: (np.array(s["mediane_Lab"]), np.array(s["ecart_typique_Lab"])) for e, s in pistes.attrs["stats"].items()
    }
    ecart_min = np.array([cfg.equipes.ecart_min_L, cfg.equipes.ecart_min_a, cfg.equipes.ecart_min_b])
    l_ = {m: stats_par_image(couleurs, pistes, stats, ecart_min, m)["A"]["ecart_typique_Lab"] for m in
          ["trajectoires", "images", "luminosite_images"]}  # fmt: skip
    assert l_["images"][0] > 2 * l_["trajectoires"][0]
    assert l_["luminosite_images"][0] == l_["images"][0]
    assert l_["luminosite_images"][1:] == l_["trajectoires"][1:]  # teinte inchangée
    with pytest.raises(ValueError, match="ecart_couleur"):
        stats_par_image(couleurs, pistes, stats, ecart_min, "autre")


def test_personne_immobile_sur_la_ligne_est_hors_jeu(cfg):
    """Cas de 118576 : un remplaçant debout sur la touche, de la couleur d'une équipe, n'est pas un joueur."""
    couleurs, pred = scene()
    n = cfg.equipes.hors_jeu_duree_min_images
    bleu = couleurs[couleurs.track_id == 1]
    staff_c = pd.concat([bleu.assign(frame=bleu.frame + 50 * k) for k in range(n // 50 + 1)]).assign(track_id=30)
    staff_p = pd.DataFrame({"frame": np.arange(n + 50), "track_id": 30, "X_m": 26.0, "Y_m": -0.3})
    tout_c, tout_p = pd.concat([couleurs, staff_c], ignore_index=True), pd.concat([pred, staff_p], ignore_index=True)
    pistes = classer(tout_c, tout_p, cfg)
    assert pistes.loc[30, ["role", "equipe"]].tolist() == ["hors_jeu", "hors_jeu"]
    assert (pistes.loc[1:10, "role"] == "joueur").all()


def test_joueur_qui_longe_la_ligne_en_courant_reste_joueur(cfg):
    couleurs, pred = scene()
    n = cfg.equipes.hors_jeu_duree_min_images
    bleu = couleurs[couleurs.track_id == 1]
    c = pd.concat([bleu.assign(frame=bleu.frame + 50 * k) for k in range(n // 50 + 1)]).assign(track_id=31)
    p = pd.DataFrame({"frame": np.arange(n + 50), "track_id": 31, "X_m": np.linspace(10, 40, n + 50), "Y_m": 0.5})
    pistes = classer(pd.concat([couleurs, c], ignore_index=True), pd.concat([pred, p], ignore_index=True), cfg)
    assert pistes.loc[31, "role"] != "hors_jeu"


def test_arbitre_central_habille_comme_ses_assistants(cfg):
    """Cas de 118576 : un joueur à la couleur atypique, plus loin des équipes que l'arbitre, n'est pas l'arbitre."""
    couleurs, pred = scene()
    atypique = couleurs[couleurs.track_id == 1].assign(track_id=27)
    couleurs = pd.concat([couleurs, atypique], ignore_index=True)
    couleurs.loc[couleurs.track_id == 27, ["L", "a", "b"]] = COULEURS["rouge"][0]  # très loin des deux équipes
    pred = pd.concat([pred, pred[pred.track_id == 1].assign(track_id=27, X_m=45.0, Y_m=40.0)], ignore_index=True)
    pistes = classer(couleurs, pred, cfg)
    assert pistes.loc[23, "role"] == "arbitre"
    assert pistes.loc[27, "role"] == "joueur"
