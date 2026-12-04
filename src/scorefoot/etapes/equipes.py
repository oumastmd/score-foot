"""Étape « équipes » : équipe et rôle de chaque trajectoire, par la couleur des maillots.

Entrée : trajectoires.parquet. Sorties : equipes.parquet, resume_equipes.json,
equipes_planche.jpg, et si demandé equipes.mp4 + equipes_apercu.jpg.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from scorefoot.config import Config
from scorefoot.equipes.classement import classer, purete
from scorefoot.equipes.couleur import extraire_couleurs
from scorefoot.manifest import ecrire_manifest, empreinte
from scorefoot.schemas import ecrire_table, lire_table
from scorefoot.visu.annotations import planche, video_equipes

log = logging.getLogger(__name__)


def lancer(video, dossier, cfg: Config, sans_video: bool = False) -> dict:
    t0 = time.time()
    dossier = Path(dossier)
    pred = lire_table(dossier / "trajectoires.parquet", "trajectoires")
    pred = pred[pred.garde]
    couleurs = extraire_couleurs(str(video), pred, cfg.equipes.pas_images, cfg.equipes)
    pistes = classer(couleurs, pred, cfg)
    pistes["purete"] = purete(couleurs, pistes, pistes.attrs["stats"])
    ecrire_table(pistes.drop(columns="groupe").reset_index(), dossier / "equipes.parquet", "equipes")

    planche(video, pred, pistes, dossier / "equipes_planche.jpg")
    if not sans_video:
        video_equipes(video, pred, pistes, dossier / "equipes.mp4", dossier / "equipes_apercu.jpg")

    # Présents en même temps : on compte par image, pour ne pas additionner des morceaux de trajectoire.
    roles = pred.merge(pistes[["equipe", "role"]], left_on="track_id", right_index=True)
    par_image = roles.groupby(["frame", "equipe", "role"]).size().unstack(["equipe", "role"], fill_value=0)
    resume = {
        "couleurs_equipes": pistes.attrs["stats"],
        "trajectoires": {"/".join(k): int(v) for k, v in pistes.groupby(["equipe", "role"]).size().items()},
        "presents_par_image_mediane": {"/".join(k): int(v) for k, v in par_image.median().items()},
        "purete_mediane": float(pistes.purete.median()),
        "trajectoires_purete_inf_80": pistes.index[pistes.purete < 0.8].tolist(),
    }
    json.dump(resume, open(dossier / "resume_equipes.json", "w"), indent=2, ensure_ascii=False)
    ecrire_manifest(
        dossier,
        "equipes",
        {"equipes": cfg.en_dict()["equipes"], "terrain": cfg.en_dict()["terrain"]},
        {"video": {"chemin": str(video), "sha256": empreinte(video)}},
        time.time() - t0,
    )
    log.info("Équipes : %s", resume["presents_par_image_mediane"])
    return resume
