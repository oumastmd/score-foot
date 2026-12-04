"""Interface commune des détecteurs : le reste du pipeline ne dépend que de ceci.

Changer de modèle (Ultralytics → RF-DETR) ne doit toucher qu'une implémentation.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

COLONNES = ["x1", "y1", "x2", "y2", "conf", "classe"]


class Detecteur(Protocol):
    """Détecte les personnes dans une image BGR (OpenCV).

    Renvoie un tableau avec les colonnes `COLONNES` : boîte en pixels (float32),
    confiance (float32) et classe (int64).
    """

    nom: str

    def detecter(self, image: np.ndarray) -> pd.DataFrame: ...


def tableau_vide() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": np.zeros(0, np.float32),
            "y1": np.zeros(0, np.float32),
            "x2": np.zeros(0, np.float32),
            "y2": np.zeros(0, np.float32),
            "conf": np.zeros(0, np.float32),
            "classe": np.zeros(0, np.int64),
        }
    )
