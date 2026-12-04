"""Test d'intégration : tout le pipeline sur une vidéo synthétique générée par le test.

Terrain vert, 10 joueurs bleus, 10 blancs, un gardien jaune, un rouge, un arbitre et un
arbitre assistant en noir, qui se déplacent. Un faux détecteur renvoie les boîtes exactes :
on teste toute la logique (suivi, équipes, correction, évaluation, fichiers, manifest)
sans dépendre d'un modèle de détection.
"""

import json

import numpy as np
import pandas as pd
import pytest

from scorefoot.etapes import correction, equipes, suivi
from scorefoot.io.video import ouvrir_ecriture

LARGEUR, HAUTEUR, FPS, N_IMAGES = 640, 360, 25.0, 60
PELOUSE = (40, 140, 40)  # BGR
COULEURS = {"bleu": (200, 100, 30), "blanc": (235, 235, 235), "noir": (35, 35, 35),
            "jaune": (30, 220, 230), "rouge": (40, 40, 210)}  # fmt: skip
W_BOITE, H_BOITE = 14, 36


def vers_pixels(X, Y):
    """Terrain de 105 × 68 m vu de dessus, dans un cadre de 600 × 320 px."""
    return 20 + X / 105 * 600, 20 + Y / 68 * 320


def scene():
    """(identifiant, couleur, rôle attendu, X, Y) au départ ; tout le monde avance de 2,5 m/s."""
    personnes = []
    for i in range(10):
        personnes.append((i + 1, "bleu", "A/joueur", 20 + 3 * i, 12 + 4.5 * i))
        personnes.append((i + 11, "blanc", "B/joueur", 55 + 3 * i, 12 + 4.5 * i))
    personnes += [
        (21, "jaune", "A/gardien", 6, 34),
        (22, "rouge", "B/gardien", 99, 34),
        (23, "noir", "arbitre/arbitre", 52, 30),
        (24, "noir", "arbitre/arbitre_assistant", 60, 67.5),
    ]
    return personnes


@pytest.fixture(scope="module")
def donnees(tmp_path_factory):
    """Vidéo, points clés, annotations et boîtes du faux détecteur."""
    dossier = tmp_path_factory.mktemp("synthetique")
    rng = np.random.default_rng(0)
    # Nuance propre à chaque joueur, du même ordre que sur les vraies vidéos (±5 par canal).
    nuances = {pid: rng.integers(-5, 6, 3) for pid, *_ in scene()}

    boites_par_image, gt = [], []
    video = ouvrir_ecriture(dossier / "match.mp4", LARGEUR, HAUTEUR, FPS)
    for f in range(N_IMAGES):
        img = np.zeros((HAUTEUR, LARGEUR, 3), np.uint8)
        img[:] = PELOUSE
        boites = []
        for pid, couleur, role, X, Y in scene():
            px, py = vers_pixels(X + 0.1 * f, Y)
            x1, y1, x2, y2 = px - W_BOITE / 2, py - H_BOITE, px + W_BOITE / 2, py
            teinte = np.clip(np.array(COULEURS[couleur]) + nuances[pid], 0, 255).tolist()
            img[int(y1) : int(y2), int(x1) : int(x2)] = teinte
            boites.append((x1, y1, x2, y2))
            if not role.startswith("arbitre"):  # comme SoccerTrack : seuls les 22 joueurs sont annotés
                gt.append(("synth", f, pid, x1, y1, x2 - x1, y2 - y1))
        video.send(img)
        b = np.array(boites, dtype=np.float32)
        boites_par_image.append(pd.DataFrame({"x1": b[:, 0], "y1": b[:, 1], "x2": b[:, 2], "y2": b[:, 3],
                                              "conf": np.full(len(b), 0.9, np.float32),
                                              "classe": np.zeros(len(b), np.int64)}))  # fmt: skip
    video.close()

    X, Y = np.meshgrid(np.linspace(0, 105, 8), np.linspace(0, 68, 6))
    points = {"(%s, %s)" % (x, y): list(vers_pixels(x, y)) for x, y in zip(X.ravel(), Y.ravel(), strict=True)}
    json.dump(points, open(dossier / "points_cles.json", "w"))
    pd.DataFrame(gt, columns=["sequence", "frame", "track_id", "x", "y", "w", "h"]).to_parquet(dossier / "gt.parquet")
    return dossier, boites_par_image


class FauxDetecteur:
    """Renvoie, image après image, les boîtes exactes de la scène."""

    nom = "faux"

    def __init__(self, boites_par_image):
        self.boites, self.n = boites_par_image, 0

    def detecter(self, image):
        d = self.boites[self.n]
        self.n += 1
        return d


@pytest.fixture(scope="module")
def resultats(donnees, cfg):
    dossier, boites = donnees
    sortie = dossier / "sorties"
    video, gt = dossier / "match.mp4", dossier / "gt.parquet"
    r_suivi = suivi.lancer(video, dossier / "points_cles.json", sortie, cfg, 0.0, N_IMAGES / FPS, gt=gt,
                           sequence="synth", detecteur=FauxDetecteur(boites))  # fmt: skip
    r_equipes = equipes.lancer(video, sortie, cfg)
    r_correction = correction.lancer(video, sortie, cfg, gt=gt, sequence="synth")
    return sortie, r_suivi, r_equipes, r_correction


def test_suivi_trouve_tout_le_monde(resultats):
    _, r, _, _ = resultats
    assert r["evaluation_apres_filtre"]["rappel_detection"] >= 0.95  # ByteTrack attend 3 images pour confirmer
    assert r["trajectoires_gardees"] == 24


def test_equipes_gardiens_arbitres(resultats):
    _, _, r, _ = resultats
    attendu = {"A/joueur": 10, "A/gardien": 1, "B/joueur": 10, "B/gardien": 1,
               "arbitre/arbitre": 1, "arbitre/arbitre_assistant": 1}  # fmt: skip
    assert r["presents_par_image_mediane"] == attendu


def test_correction_une_trajectoire_par_joueur(resultats):
    _, _, _, r = resultats
    assert r["coupes"] == [] and r["trajectoires_apres"] == 22
    fin = r["evaluation"]["4_decoupe_et_recollage"]
    assert fin["changements_identifiant"] == 0
    assert fin["IDF1_toutes_personnes"] >= 0.97
    assert fin["personnes_en_trop_par_image"] == 0.0  # les arbitres sont retirés


def test_fichiers_et_manifest(resultats):
    sortie, *_ = resultats
    fichiers = ["detections_yolo11m.parquet", "trajectoires.parquet", "equipes.parquet",
                "trajectoires_corrigees.parquet", "suivi.mp4", "equipes.mp4", "suivi_corrige.mp4",
                "equipes_planche.jpg"]  # fmt: skip
    for nom in fichiers:
        assert (sortie / nom).stat().st_size > 0, nom
    manifest = json.load(open(sortie / "manifest.json"))
    assert set(manifest) == {"suivi", "equipes", "correction"}
    assert manifest["suivi"]["reglages"]["cache_reutilise"] is False
    assert len(manifest["suivi"]["entrees"]["video"]["sha256"]) == 64


def test_cache_reutilise_resultat_identique(donnees, resultats, cfg):
    """Deuxième passage : détections lues dans le cache, trajectoires identiques."""
    dossier, _ = donnees
    sortie = resultats[0]
    avant = pd.read_parquet(sortie / "trajectoires.parquet")
    suivi.lancer(dossier / "match.mp4", dossier / "points_cles.json", sortie, cfg, 0.0, N_IMAGES / FPS,
                 sans_video=True, detecteur=None)  # fmt: skip
    pd.testing.assert_frame_equal(pd.read_parquet(sortie / "trajectoires.parquet"), avant)
    assert json.load(open(sortie / "manifest.json"))["suivi"]["reglages"]["cache_reutilise"] is True
