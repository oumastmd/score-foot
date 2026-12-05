"""Contrats de données entre étapes : colonnes obligatoires et leur type.

Chaque fichier Parquet échangé entre deux étapes est vérifié à l'écriture et à la
lecture. Une colonne manquante ou d'un mauvais type fait échouer tout de suite, avec
un message qui dit quel fichier et quelle colonne.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Types attendus : "entier", "reel", "booleen", "texte".
SCHEMAS: dict[str, dict[str, str]] = {
    "detections": {
        "frame": "entier",
        "x1": "reel",
        "y1": "reel",
        "x2": "reel",
        "y2": "reel",
        "conf": "reel",
        "classe": "entier",
    },
    "trajectoires": {
        "frame": "entier",
        "track_id": "entier",
        "x1": "reel",
        "y1": "reel",
        "x2": "reel",
        "y2": "reel",
        "conf": "reel",
        "X_m": "reel",
        "Y_m": "reel",
        "garde": "booleen",
    },
    "equipes": {
        "track_id": "entier",
        "L": "reel",
        "a": "reel",
        "b": "reel",
        "X": "reel",
        "Y": "reel",
        "n": "entier",
        "distance": "reel",
        "equipe": "texte",
        "role": "texte",
        "purete": "reel",
    },
    "trajectoires_corrigees": {
        "frame": "entier",
        "track_id": "entier",
        "x1": "reel",
        "y1": "reel",
        "x2": "reel",
        "y2": "reel",
        "X_m": "reel",
        "Y_m": "reel",
        "X_lisse": "reel",
        "Y_lisse": "reel",
        "vitesse_m_s": "reel",
        "equipe": "texte",
        "role": "texte",
    },
}

_VERIFS = {
    "entier": pd.api.types.is_integer_dtype,
    "reel": pd.api.types.is_float_dtype,
    "booleen": pd.api.types.is_bool_dtype,
    "texte": lambda s: pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s),
}


class ContratNonRespecte(Exception):
    pass


def verifier(df: pd.DataFrame, schema: str, origine: str = "") -> pd.DataFrame:
    """Vérifie que `df` respecte le schéma ; renvoie `df` inchangé."""
    attendu = SCHEMAS[schema]
    manquantes = [c for c in attendu if c not in df.columns]
    if manquantes:
        raise ContratNonRespecte("%s (%s) : colonnes manquantes %s" % (origine or schema, schema, manquantes))
    mauvais = [(c, str(df[c].dtype), t) for c, t in attendu.items() if not _VERIFS[t](df[c])]
    if mauvais:
        raise ContratNonRespecte(
            "%s (%s) : types incorrects (colonne, type trouvé, type attendu) %s" % (origine or schema, schema, mauvais)
        )
    return df


def ecrire_table(df: pd.DataFrame, chemin, schema: str) -> None:
    verifier(df, schema, str(chemin))
    df.to_parquet(chemin, index=False)


def lire_table(chemin, schema: str) -> pd.DataFrame:
    if not Path(chemin).exists():
        raise FileNotFoundError("%s introuvable : lancer d'abord l'étape qui le produit." % chemin)
    return verifier(pd.read_parquet(chemin), schema, str(chemin))
