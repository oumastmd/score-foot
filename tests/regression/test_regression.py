"""Non-régression vidéo sur les extraits de référence (lent : environ 1 minute).

Lancer avec : .venv/bin/pytest -m regression
Prérequis : `scorefoot telecharger` puis, une fois, `scorefoot regression --complet` (cache des détections).
"""

import json

import pytest

from scorefoot import regression
from scorefoot.config import charger_config
from scorefoot.etapes.suivi import fichier_cache

pytestmark = pytest.mark.regression


def extraits_prets():
    manquants = [
        x.nom
        for x in map(regression.Extrait.depuis_texte, regression.EXTRAITS)
        if not (x.video.exists() and x.points_cles.exists() and fichier_cache(charger_config(), x.dossier).exists())
    ]
    return manquants


@pytest.mark.skipif(bool(extraits_prets()), reason="données de test ou cache des détections absents")
def test_aucune_regression_sur_les_extraits_de_reference(cfg, capsys):
    code = regression.executer(cfg)
    rapport = capsys.readouterr().out
    assert code == 0, rapport


def test_reference_couvre_tous_les_extraits():
    reference = json.load(open(regression.REFERENCE))["extraits"]
    assert sorted(reference) == sorted(regression.EXTRAITS_REFERENCE)
    for mesures in reference.values():
        assert set(regression.MESURES) <= set(mesures)
