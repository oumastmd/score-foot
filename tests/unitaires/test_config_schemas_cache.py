"""Configuration, contrats de données et cache des détections."""

import numpy as np
import pandas as pd
import pytest

from scorefoot.config import charger_config
from scorefoot.detection.cache import CacheIncompatible, ecrire_cache, lire_cache
from scorefoot.schemas import ContratNonRespecte, ecrire_table, lire_table, verifier

# ---------------------------------------------------------------- configuration


def test_config_par_defaut_complete(cfg):
    assert cfg.terrain.longueur_m == 105.0
    assert cfg.equipes.seuil_ecarts == 3.2
    assert cfg.correction.marge_min == 3.5


def test_config_cle_inconnue_refusee():
    with pytest.raises(ValueError, match="seuil_ecart"):
        charger_config(modifications={"equipes": {"seuil_ecart": 3.0}})


def test_config_section_inconnue_refusee():
    with pytest.raises(ValueError, match="Sections inconnues"):
        charger_config(modifications={"inexistante": {"seuil": 1}})


def test_config_cle_manquante_refusee(tmp_path):
    chemin = tmp_path / "incomplet.toml"
    chemin.write_text("[terrain]\nlongueur_m = 105.0\n")
    with pytest.raises(ValueError, match="largeur_m"):
        charger_config(chemin)


def test_config_modification_appliquee():
    cfg = charger_config(modifications={"equipes": {"seuil_ecarts": 2.5}})
    assert cfg.equipes.seuil_ecarts == 2.5
    assert cfg.equipes.seuil_autre == 23.0  # le reste ne bouge pas


# ---------------------------------------------------------------- contrats de données


def detections(n=3):
    return pd.DataFrame(
        {
            "frame": np.arange(n, dtype=np.int64),
            "x1": np.zeros(n, np.float32),
            "y1": np.zeros(n, np.float32),
            "x2": np.ones(n, np.float32),
            "y2": np.ones(n, np.float32),
            "conf": np.full(n, 0.9, np.float32),
            "classe": np.zeros(n, np.int64),
        }
    )


def test_schema_valide_accepte():
    d = detections()
    assert verifier(d, "detections") is d


def test_schema_colonne_manquante_refusee():
    with pytest.raises(ContratNonRespecte, match="colonnes manquantes.*conf"):
        verifier(detections().drop(columns="conf"), "detections")


def test_schema_mauvais_type_refuse():
    with pytest.raises(ContratNonRespecte, match="frame"):
        verifier(detections().assign(frame=1.5), "detections")


def test_table_ecriture_lecture(tmp_path):
    ecrire_table(detections(), tmp_path / "d.parquet", "detections")
    pd.testing.assert_frame_equal(lire_table(tmp_path / "d.parquet", "detections"), detections())


def test_table_absente_message_clair(tmp_path):
    with pytest.raises(FileNotFoundError, match="lancer d'abord"):
        lire_table(tmp_path / "absent.parquet", "detections")


# ---------------------------------------------------------------- cache des détections

REGLAGES = {"video": "v.mp4", "modele": "m.pt", "imgsz": 4096, "conf": 0.1, "debut_image": 0, "nb_images": 3}


def test_cache_absent_renvoie_none(tmp_path):
    assert lire_cache(tmp_path / "detections.parquet", REGLAGES) is None


def test_cache_aller_retour_identique(tmp_path):
    chemin = tmp_path / "detections.parquet"
    ecrire_cache(chemin, detections(), REGLAGES, derniere_image=2)
    relu = lire_cache(chemin, REGLAGES)
    pd.testing.assert_frame_equal(relu, detections())
    assert relu.attrs["derniere_image"] == 2


def test_cache_autres_reglages_refuse(tmp_path):
    chemin = tmp_path / "detections.parquet"
    ecrire_cache(chemin, detections(), REGLAGES, derniere_image=2)
    with pytest.raises(CacheIncompatible, match="imgsz"):
        lire_cache(chemin, {**REGLAGES, "imgsz": 640})
