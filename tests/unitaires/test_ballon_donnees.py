"""Jeu d'entraînement du ballon : identification de la piste, balle cachée, tuiles, format COCO."""

import json

import cv2
import numpy as np
import pandas as pd

from scorefoot.ballon import donnees

RNG = np.random.default_rng(0)


def gt_synthetique(n=20):
    """22 joueurs (hauts, 14 × 40) et un ballon (10 × 9) qui se déplace."""
    lignes = []
    for f in range(1, n + 1):
        for j in range(22):
            lignes.append((f, j, 100 + 40 * j, 300, 14, 40, 1, -1, -1, -1))
        lignes.append((f, 22, 200 + 20 * f, 500, 10, 9, 1, -1, -1, -1))
    return pd.DataFrame(lignes)


def test_identifier_ballon_la_plus_petite_piste_carree():
    gt = gt_synthetique().iloc[:, :6]
    gt.columns = ["frame", "id", "x", "y", "w", "h"]
    assert donnees.identifier_ballon(gt) == 22


def test_aucune_piste_ressemblant_a_un_ballon():
    gt = gt_synthetique().iloc[:, :6]
    gt.columns = ["frame", "id", "x", "y", "w", "h"]
    assert donnees.identifier_ballon(gt[gt.id != 22]) is None  # joueurs seulement : 14 × 40, pas carré


def test_balle_cachee_derriere_un_joueur():
    joueur = np.array([[100.0, 300.0, 20.0, 60.0]])
    assert donnees.balle_cachee(np.array([105.0, 320.0, 10.0, 9.0]), joueur)  # entièrement dans la boîte du joueur
    assert not donnees.balle_cachee(np.array([130.0, 320.0, 10.0, 9.0]), joueur)  # à côté
    assert not donnees.balle_cachee(np.array([95.0, 320.0, 10.0, 9.0]), joueur)  # à moitié dedans seulement


def test_tuile_positive_contient_toute_la_boite_et_reste_dans_l_image():
    for _ in range(200):
        x, y = RNG.uniform(0, 1900), RNG.uniform(0, 400)
        x0, y0 = donnees.tuile_positive((x, y, 12, 12), 2000, 500, 256, RNG)
        assert 0 <= x0 <= 2000 - 256 and 0 <= y0 <= 500 - 256
        assert x0 <= x and x + 12 <= x0 + 256 and y0 <= y and y + 12 <= y0 + 256


def test_tuile_negative_sans_le_ballon():
    for _ in range(100):
        x0, y0 = donnees.tuile_negative((1000, 200, 12, 12), 2000, 500, 256, RNG)
        assert not (x0 - 10 <= 1000 <= x0 + 256 + 10 and y0 - 10 <= 200 <= y0 + 256 + 10)


def test_construire_ecrit_un_jeu_coco_coherent(tmp_path):
    clip = tmp_path / "clip1"
    (clip / "gt").mkdir(parents=True)
    gt_synthetique(20).to_csv(clip / "gt/gt.txt", header=False, index=False)
    w = cv2.VideoWriter(str(clip / "img1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1200, 700))
    for _ in range(20):
        w.write(np.full((700, 1200, 3), 90, np.uint8))
    w.release()
    clips = {"train": [(clip / "img1.mp4", clip / "gt/gt.txt")]}
    bilan = donnees.construire(clips, tmp_path / "jeu", taille=320, pas=5)
    assert bilan["train"]["ballons"] > 0 and bilan["train"]["clips_ignores"] == 0
    coco = json.load(open(tmp_path / "jeu/train/_annotations.coco.json"))
    assert len(coco["images"]) == 2 * bilan["train"]["ballons"]  # une positive et une négative par image retenue
    assert {c["name"] for c in coco["categories"]} == {"objets", "ballon"}
    a = coco["annotations"][0]
    x, y, w_, h_ = a["bbox"]
    assert 0 <= x and 0 <= y and x + w_ <= 320 and y + h_ <= 320
    img = cv2.imread(str(tmp_path / "jeu/train" / coco["images"][a["image_id"] - 1]["file_name"]))
    assert img.shape[:2] == (320, 320)
