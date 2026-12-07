"""Clips par joueur : fenêtres (A1), montage (A2), correspondance des identifiants (A3), alignement des actions."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from scorefoot.actions.alignement import chercher_decalage, identifiants_joueurs
from scorefoot.clips import correspondance, montage, rendu
from scorefoot.clips.produire import produire
from scorefoot.config import charger_config

FPS = 25.0


def actions(*lignes):
    return pd.DataFrame(lignes, columns=["joueur", "image", "type"])


# ---------------------------------------------------------------- A1 : fenêtres


def test_fenetre_autour_de_l_action_bornee_a_la_video():
    f = montage.fenetres(actions((3, 100, "PASS"), (3, 10, "SHOT"), (3, 990, "DRIVE")), FPS, 2.0, 2.0, 1000)
    assert f[["debut", "fin"]].values.tolist() == [[50, 150], [0, 60], [940, 1000]]


def test_fenetres_se_fusionnent_par_joueur_et_pas_entre_joueurs():
    a = actions((1, 100, "PASS"), (1, 160, "SHOT"), (2, 120, "PASS"), (1, 600, "DRIVE"))
    f = montage.fenetres(a, FPS, 2, 2, 5000)
    m = montage.fusionner(f)
    un = m[m.joueur == 1]
    assert un[["debut", "fin"]].values.tolist() == [[50, 210], [550, 650]]  # 100 et 160 se chevauchent
    assert un.types.tolist() == ["PASS+SHOT", "DRIVE"]
    assert m[m.joueur == 2][["debut", "fin"]].values.tolist() == [[70, 170]]


def test_ecart_de_fusion_colle_deux_fenetres_proches():
    f = montage.fenetres(actions((1, 100, "A"), (1, 230, "B")), FPS, 1, 1, 5000)  # [75,125) et [205,255)
    assert len(montage.fusionner(f, ecart_max_images=0)) == 2
    assert len(montage.fusionner(f, ecart_max_images=80)) == 1


def test_actions_incompletes_refusees():
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        montage.fenetres(pd.DataFrame({"joueur": [1]}), FPS, 1, 1, 100)


# ---------------------------------------------------------------- A3 : correspondance


def test_fusions_en_chaine_prennent_le_plus_petit_identifiant():
    t = correspondance.table_fusions([[3, 17], [17, 9], [20, 21]])
    assert t == {3: 3, 17: 3, 9: 3, 20: 20, 21: 20}
    with pytest.raises(ValueError, match="au moins deux"):
        correspondance.table_fusions([[5]])


def test_appliquer_remplace_les_identifiants_fusionnes():
    a = correspondance.appliquer(actions((17, 1, "x"), (4, 2, "y")), {"fusions": [[3, 17]], "noms": {}})
    assert a.joueur.tolist() == [3, 4]


def test_nom_de_fichier_sans_caracteres_dangereux():
    assert correspondance.nom_fichier(7, {}) == "joueur_07"
    assert correspondance.nom_fichier(7, {7: "Ali"}) == "joueur_07_Ali"
    assert correspondance.nom_fichier(7, {7: "../Ali/ B?"}) == "joueur_07_Ali_B"


def test_lire_refuse_les_cles_inconnues(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"fusion": [[1, 2]]}))
    with pytest.raises(ValueError, match="Clés inconnues"):
        correspondance.lire(f)
    f.write_text(json.dumps({"fusions": [[1, 2]], "noms": {"1": "Ali"}}))
    assert correspondance.lire(f) == {"fusions": [[1, 2]], "noms": {1: "Ali"}}


# ---------------------------------------------------------------- A2 : montage


def video_synthetique(chemin, n=200, taille=(64, 48)):
    w = cv2.VideoWriter(str(chemin), cv2.VideoWriter_fourcc(*"mp4v"), FPS, taille)
    for i in range(n):
        w.write(np.full((taille[1], taille[0], 3), i % 255, np.uint8))
    w.release()


def nb_images(chemin):
    c = cv2.VideoCapture(str(chemin))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    return n


def test_montage_par_joueur_avec_fusion_et_noms(tmp_path):
    video = tmp_path / "match.mp4"
    video_synthetique(video, n=300)
    corr = tmp_path / "corr.json"
    corr.write_text(json.dumps({"fusions": [[3, 17]], "noms": {"3": "Ali"}}))
    a = actions((3, 60, "PASS"), (17, 200, "SHOT"), (5, 100, "DRIVE"))
    cfg = charger_config(modifications={"clips": {"avant_s": 1.0, "apres_s": 1.0, "ecart_fusion_s": 0.0}})
    r = produire(video, a, tmp_path / "sortie", cfg, corr)
    assert set(r["joueurs"]) == {3, 5}  # 17 fusionné dans 3
    assert (tmp_path / "sortie/joueur_03_Ali.mp4").exists() and (tmp_path / "sortie/joueur_05.mp4").exists()
    assert (tmp_path / "sortie/clips.json").exists()
    duree3 = nb_images(tmp_path / "sortie/joueur_03_Ali.mp4")
    assert abs(duree3 - 100) <= 6  # deux segments de 2 s (50 images)
    assert abs(r["joueurs"][3]["duree_s"] - 4.0) < 0.1


# ---------------------------------------------------------------- alignement des actions


def scene(decalage=300, n_clip=400, n_joueurs=6, seed=0):
    rng = np.random.default_rng(seed)
    P = np.cumsum(rng.normal(0, 0.3, (n_clip, n_joueurs, 2)), axis=0) + rng.uniform(10, 90, (1, n_joueurs, 2))
    images = np.sort(rng.choice(np.arange(0, decalage + n_clip + 200), 120, replace=False))
    acteur = rng.integers(0, n_joueurs, len(images))
    ballon = np.full((len(images), 2), 500.0)  # hors du terrain tant qu'on n'est pas dans le clip
    dans = (images >= decalage) & (images < decalage + n_clip)
    ballon[dans] = P[images[dans] - decalage, acteur[dans]] + rng.normal(0, 0.5, (dans.sum(), 2))
    return P, images, ballon, acteur, decalage, dans


def test_alignement_retrouve_le_decalage_du_clip():
    P, images, ballon, acteur, decalage, _ = scene()
    ecart, o, n = chercher_decalage(P, images, ballon)
    assert abs(o - decalage) <= 2 and ecart < 1.0 and n > 20  # à une ou deux images près : les joueurs bougent peu


def test_identifiants_joueurs_un_pour_un_avec_contrainte_d_equipe():
    P, images, ballon, acteur, decalage, dans = scene()
    joueur = np.array([f"p{a}" for a in acteur[dans]])
    table, accord = identifiants_joueurs(P, images[dans] - decalage, ballon[dans], joueur)
    assert {j: c for j, c in table.items()} == {f"p{i}": i for i in range(6) if f"p{i}" in table}
    assert accord > 0.9
    cote = np.where(acteur[dans] < 3, "left", "right")
    equipes = np.array(["A", "A", "A", "B", "B", "B"], object)
    table2, _ = identifiants_joueurs(P, images[dans] - decalage, ballon[dans], joueur, cote, equipes)
    assert table2 == table


# ---------------------------------------------------------------- recadrage et surlignage


def boites(frames, x=100.0, y=200.0, w=20.0, h=50.0):
    return pd.DataFrame({"frame": frames, "x1": x, "y1": y, "x2": x + w, "y2": y + h})


def test_trou_de_detection_comble_entre_images_voisines():
    b = boites([10, 11, 14, 15]).assign(x1=[100, 110, 140, 150.0], x2=[120, 130, 160, 170.0])
    p = rendu.boites_du_joueur(b, 10, 16)
    assert len(p) == 6 and not p.isna().any().any()
    assert p.x1.tolist() == [100, 110, 120, 130, 140, 150]


def test_joueur_jamais_vu_dans_la_fenetre():
    assert rendu.boites_du_joueur(boites([100, 101]), 10, 20) is None


def test_vue_reste_dans_l_image_et_pieds_sous_le_centre():
    assert rendu.vue(np.array([5.0, 5.0]), 960, 540, 4096, 1080) == (0, 0)
    assert rendu.vue(np.array([4090.0, 1075.0]), 960, 540, 4096, 1080) == (4096 - 960, 1080 - 540)
    x0, y0 = rendu.vue(np.array([2000.0, 600.0]), 960, 540, 4096, 1080)
    assert x0 == 1520 and y0 == 600 - 324  # les pieds à 60 % de la hauteur de la vue


def test_centre_lisse_ne_tremble_pas():
    rng = np.random.default_rng(0)
    b = boites(range(100)).assign(x1=100 + rng.normal(0, 3, 100), x2=120 + rng.normal(0, 3, 100))
    brut = np.abs(np.diff((b.x1 + b.x2) / 2)).mean()
    assert np.abs(np.diff(rendu.centres_lisses(b, 25)[:, 0])).mean() < 0.3 * brut


@pytest.mark.parametrize("mode", ["recadre", "surligne"])
def test_rendu_dimensions_et_duree(tmp_path, mode):
    video = tmp_path / "m.mp4"
    video_synthetique(video, n=120, taille=(320, 180))
    cfg = charger_config(modifications={"clips": {"mode": mode, "vue_largeur_px": 160, "vue_hauteur_px": 90,
                                                  "sortie_largeur_px": 256, "lissage_s": 0.2}}).clips  # fmt: skip
    seg = pd.DataFrame({"debut": [10, 70], "fin": [40, 100]})
    b = boites(range(0, 120), x=150, y=60, w=10, h=30)
    sortie = rendu.rendre(video, seg, b, FPS, tmp_path / "j.mp4", cfg, "#7")
    c = cv2.VideoCapture(str(sortie))
    assert (int(c.get(3)), int(c.get(4))) == (256, 144)
    assert abs(int(c.get(7)) - 60) <= 3
    ok, image = c.read()
    assert ok and (image[..., 1] > 200).any() and (image[..., 2] > 200).any()  # l'ellipse jaune est dessinée
