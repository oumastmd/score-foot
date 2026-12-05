"""Choix du tracker : chaque tracker suit des joueurs simples sans perdre leur identité."""

import numpy as np
import pytest
import supervision as sv

from scorefoot.config import charger_config
from scorefoot.suivi.en_ligne import TRACKERS, creer_tracker


def joueurs(image, scores=(0.9, 0.3)):
    """Deux joueurs qui avancent de 2 px par image, loin l'un de l'autre."""
    xyxy = np.array([[100 + 2 * image, 50, 120 + 2 * image, 100], [400 + 2 * image, 50, 420 + 2 * image, 100]])
    return sv.Detections(
        xyxy=xyxy.astype(np.float32), confidence=np.array(scores, np.float32), class_id=np.zeros(2, np.int64)
    )


def identites_suivies(nom, scores):
    suivre = creer_tracker(charger_config(modifications={"suivi": {"tracker": nom}}), fps=25.0)
    identites = {}
    for image in range(40):
        sortie = suivre(joueurs(image, scores))
        assert (sortie.tracker_id >= 0).all(), "aucun identifiant -1 ne doit sortir"
        for x1, tid in zip(sortie.xyxy[:, 0], sortie.tracker_id, strict=True):
            identites.setdefault(int(x1 > 300), set()).add(int(tid))
    return identites


@pytest.mark.parametrize("nom", TRACKERS)
def test_deux_joueurs_identites_stables(nom):
    identites = identites_suivies(nom, (0.9, 0.4))
    assert set(identites) == {0, 1}, nom
    assert all(len(ids) == 1 for ids in identites.values()), (nom, identites)
    assert identites[0] != identites[1]


@pytest.mark.parametrize("nom", [t for t in TRACKERS if t != "supervision_bytetrack"])
def test_joueur_au_score_modeste_suivi(nom):
    """Avec `seuil_confiance_haute` aligné à 0,25, un joueur détecté à 0,3 est suivi."""
    assert 1 in identites_suivies(nom, (0.9, 0.3)), nom


def test_supervision_bytetrack_ajoute_0_1_au_seuil_d_activation():
    """Comportement connu du ByteTrack de supervision : une trajectoire ne naît qu'au-dessus de seuil + 0,1."""
    assert 1 not in identites_suivies("supervision_bytetrack", (0.9, 0.34))
    assert 1 in identites_suivies("supervision_bytetrack", (0.9, 0.36))


def test_tracker_inconnu_refuse():
    with pytest.raises(ValueError, match="Tracker inconnu"):
        creer_tracker(charger_config(modifications={"suivi": {"tracker": "deepsort"}}), fps=25.0)
