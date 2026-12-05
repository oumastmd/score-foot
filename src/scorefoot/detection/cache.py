"""Cache des détections : la détection est l'étape la plus lente, on ne la refait pas.

Le cache (`detections_<modèle>.parquet`) est accompagné d'un `.json`, qui décrit les
réglages qui l'ont produit. Un cache produit avec d'autres réglages est refusé.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


class CacheIncompatible(Exception):
    pass


def ecrire_cache(chemin, detections: pd.DataFrame, reglages: dict, derniere_image: int) -> None:
    """Enregistre les détections brutes (avant tout filtre) avec les réglages qui les ont produites."""
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    detections.to_parquet(chemin, index=False)
    json.dump(
        {**reglages, "derniere_image": int(derniere_image)},
        open(Path(chemin).with_suffix(".json"), "w"),
        indent=2,
        ensure_ascii=False,
    )


def lire_cache(chemin, reglages: dict) -> pd.DataFrame | None:
    """Détections du cache, ou None s'il n'existe pas. `CacheIncompatible` si les réglages ont changé."""
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    meta = json.load(open(chemin.with_suffix(".json")))
    differents = {k: (meta.get(k), v) for k, v in reglages.items() if meta.get(k) != v}
    if differents:
        raise CacheIncompatible(
            "Le cache %s a été produit avec d'autres réglages %s. Relancer avec --recalculer." % (chemin, differents)
        )
    detections = pd.read_parquet(chemin)
    detections.attrs["derniere_image"] = meta["derniere_image"]
    return detections
