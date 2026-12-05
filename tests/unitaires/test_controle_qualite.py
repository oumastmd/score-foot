"""Outil de contrôle qualité croisé (scripts/qualite) : classement des alertes."""

import importlib.util
from pathlib import Path

import numpy as np

CHEMIN = Path(__file__).resolve().parents[2] / "scripts/qualite/controle_croise.py"
spec = importlib.util.spec_from_file_location("controle_croise", CHEMIN)
controle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controle)


def boite(x):
    return [x, 0.0, x + 20.0, 50.0]


def test_les_quatre_types_d_alerte():
    gt = np.array([boite(0), boite(100), boite(200), boite(300)])  # 4 joueurs annotés
    rf = np.array([boite(0), boite(300), boite(400), boite(500)])  # notre modèle
    yo = np.array([boite(0), boite(100), boite(300), boite(400)])  # YOLO
    alertes = controle.comparer_image(gt, rf, yo, 0.5)
    types = {(t, int(b[0])) for t, b in alertes}
    assert types == {
        ("A", 100),  # annoté, vu par YOLO, manqué par notre modèle
        ("B", 200),  # annoté, manqué par les deux
        ("C", 400),  # vu par les deux, non annoté
        ("D", 500),  # vu par notre modèle seul
    }


def test_aucune_alerte_quand_tout_concorde():
    gt = np.array([boite(0), boite(100)])
    assert controle.comparer_image(gt, gt.copy(), gt.copy(), 0.5) == []
