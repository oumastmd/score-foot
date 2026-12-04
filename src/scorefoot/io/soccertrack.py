"""Lecture des annotations du dataset de test SoccerTrack v2 (CC BY 4.0)."""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq


def charger_gt(chemin, sequence: str, frames) -> pd.DataFrame:
    """Boîtes annotées des joueurs d'une séquence, entre la première et la dernière image de `frames`.

    Colonnes : frame, track_id, x, y, w, h, x1, y1, x2, y2 (pixels).
    """
    t = pq.read_table(
        chemin,
        columns=["sequence", "frame", "track_id", "x", "y", "w", "h"],
        filters=[("sequence", "=", sequence), ("frame", ">=", frames[0]), ("frame", "<=", frames[-1])],
    )
    gt = pd.DataFrame({c: t[c].to_numpy() for c in ["frame", "track_id", "x", "y", "w", "h"]})
    return gt.assign(x1=gt.x, y1=gt.y, x2=gt.x + gt.w, y2=gt.y + gt.h)
