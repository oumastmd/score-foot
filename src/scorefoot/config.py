"""Configuration du pipeline : tous les seuils, lus depuis un fichier TOML.

Les valeurs par défaut sont dans `configs/defaut.toml`. Une clé inconnue ou manquante
fait échouer le chargement : une faute de frappe ne doit jamais passer inaperçue.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
CONFIG_DEFAUT = RACINE / "configs" / "defaut.toml"


@dataclass(frozen=True)
class Terrain:
    longueur_m: float
    largeur_m: float


@dataclass(frozen=True)
class Detection:
    moteur: str
    confiance_min: float
    peripherique: str
    modele: str
    taille_image: int
    rfdetr_taille: str
    rfdetr_hauteur: int
    rfdetr_largeur: int
    rfdetr_tuile_px: int
    rfdetr_tuile_chevauchement_px: int
    rfdetr_demi_precision: bool
    hf_modele: str
    hf_tuile_px: int
    hf_tuile_chevauchement_px: int
    hf_taille_entree: int
    hf_demi_precision: bool


@dataclass(frozen=True)
class Suivi:
    tracker: str
    seuil_confiance_haute: float
    marge_terrain_m: float
    bytetrack_seuil_activation: float
    bytetrack_memoire_images: int
    bytetrack_seuil_appariement: float
    bytetrack_images_consecutives: int
    pistes_duree_min_s: float
    pistes_part_min_terrain: float
    pistes_marge_stricte_m: float


@dataclass(frozen=True)
class Equipes:
    pas_images: int
    bande_haut: float
    bande_bas: float
    bande_gauche: float
    bande_droite: float
    pelouse_teinte_min: int
    pelouse_teinte_max: int
    pelouse_saturation_min: int
    pixels_min: int
    seuil_autre: float
    poids_luminosite: float
    seuil_ecarts: float
    ecart_min_L: float
    ecart_min_a: float
    ecart_min_b: float
    kmeans_essais: int
    kmeans_iterations: int
    kmeans_graine: int
    gardien_couloir_m: float
    gardien_meme_couleur: float
    assistant_couloir_m: float
    arbitre_meme_couleur: float
    arbitre_chevauchement_max_images: int
    ecart_couleur: str
    arbitre_couleur_assistants: float
    hors_jeu_etendue_m: float
    hors_jeu_marge_ligne_m: float
    hors_jeu_duree_min_images: int


@dataclass(frozen=True)
class Correction:
    pas_images: int
    score_max: float
    fenetre_s: float
    duree_min_s: float
    marge_min: float
    ecart_max_s: float
    chevauchement_max_images: int
    vitesse_max_m_s: float
    tolerance_m: float
    cout_par_seconde: float
    bord_s: float
    lissage_fenetre_images: int
    vitesse_fenetre_s: float


@dataclass(frozen=True)
class Evaluation:
    seuil_iou: float


@dataclass(frozen=True)
class Clips:
    avant_s: float
    apres_s: float
    ecart_fusion_s: float
    mode: str
    vue_largeur_px: float
    vue_hauteur_px: float
    sortie_largeur_px: float
    lissage_s: float


@dataclass(frozen=True)
class Ballon:
    confiance_min: float
    marge_terrain_m: float
    vitesse_max_m_s: float
    marge_position_m: float
    fenetre_images: int
    penalite_trou: float
    penalite_distance: float
    biais_noeud: float
    penalite_rupture: float


@dataclass(frozen=True)
class Config:
    terrain: Terrain
    detection: Detection
    suivi: Suivi
    equipes: Equipes
    correction: Correction
    evaluation: Evaluation
    clips: Clips
    ballon: Ballon

    def en_dict(self) -> dict:
        return asdict(self)


def _section(classe, valeurs: dict, nom: str):
    attendues = {f.name for f in fields(classe)}
    inconnues, manquantes = set(valeurs) - attendues, attendues - set(valeurs)
    if inconnues or manquantes:
        raise ValueError(
            "Section [%s] : clés inconnues %s, clés manquantes %s" % (nom, sorted(inconnues), sorted(manquantes))
        )
    return classe(**valeurs)


def charger_config(chemin: str | Path | None = None, modifications: dict | None = None) -> Config:
    """Charge la configuration. `modifications` remplace des valeurs : {"equipes": {"seuil_ecarts": 3.0}}."""
    with open(chemin or CONFIG_DEFAUT, "rb") as f:
        brut = tomllib.load(f)
    for section, valeurs in (modifications or {}).items():
        brut.setdefault(section, {}).update(valeurs)
    # SCOREFOOT_PERIPHERIQUE (cuda, mps, cpu) impose le périphérique de calcul, par exemple sur Kaggle.
    if os.environ.get("SCOREFOOT_PERIPHERIQUE"):
        brut.setdefault("detection", {})["peripherique"] = os.environ["SCOREFOOT_PERIPHERIQUE"]
    sections = {f.name: f.type for f in fields(Config)}
    inconnues = set(brut) - set(sections)
    if inconnues:
        raise ValueError("Sections inconnues dans la configuration : %s" % sorted(inconnues))
    classes = {
        "terrain": Terrain,
        "detection": Detection,
        "suivi": Suivi,
        "equipes": Equipes,
        "correction": Correction,
        "evaluation": Evaluation,
        "clips": Clips,
        "ballon": Ballon,
    }
    return Config(**{nom: _section(classes[nom], brut.get(nom, {}), nom) for nom in classes})
