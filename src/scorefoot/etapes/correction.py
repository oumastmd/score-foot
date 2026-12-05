"""Étape « correction » : découpe aux échanges d'identifiant, recollage, retrait des arbitres.

Entrées : trajectoires.parquet, equipes.parquet, resume_equipes.json. Sorties :
trajectoires_corrigees.parquet, resume_correction.json, et si demandé suivi_corrige.mp4.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from scorefoot.config import Config
from scorefoot.equipes.couleur import extraire_couleurs
from scorefoot.evaluation.metriques import evaluer
from scorefoot.io.soccertrack import charger_gt
from scorefoot.io.video import infos_video
from scorefoot.manifest import ecrire_manifest, empreinte
from scorefoot.schemas import ecrire_table, lire_table
from scorefoot.suivi.correction import (
    ROLES_ARBITRES,
    appliquer,
    decouper,
    recoller,
    renumeroter,
    resumer_morceaux,
    scores_couleur,
)
from scorefoot.suivi.lissage import ajouter_lissage
from scorefoot.visu.annotations import video_equipes

log = logging.getLogger(__name__)


def lancer(video, dossier, cfg: Config, gt=None, sequence: str | None = None, sans_video: bool = False) -> dict:
    t0 = time.time()
    dossier = Path(dossier)
    r = cfg.correction
    fps = infos_video(video).fps

    tout = lire_table(dossier / "trajectoires.parquet", "trajectoires")
    pred = tout[tout.garde].drop(columns="garde")
    pistes = lire_table(dossier / "equipes.parquet", "equipes").set_index("track_id")
    stats = json.load(open(dossier / "resume_equipes.json"))["couleurs_equipes"]

    scores = scores_couleur(extraire_couleurs(str(video), pred, r.pas_images, cfg.equipes), stats, r.score_max)
    pred, coupes = decouper(pred, scores, pistes, fps, r)
    morceaux = resumer_morceaux(pred, pistes, n_bord=int(fps * r.bord_s))
    chaine_de, suivant = recoller(morceaux, fps, r)
    corrige, equipe_finale = renumeroter(appliquer(pred, morceaux, chaine_de, suivant), morceaux, chaine_de)
    corrige = ajouter_lissage(corrige, fps, r.lissage_fenetre_images, r.vitesse_fenetre_s)
    ecrire_table(
        corrige.drop(columns=["morceau", "score"]), dossier / "trajectoires_corrigees.parquet", "trajectoires_corrigees"
    )
    if not sans_video:
        video_equipes(
            video, corrige, equipe_finale, dossier / "suivi_corrige.mp4", dossier / "suivi_corrige_apercu.jpg"
        )

    resume = {
        "coupes": coupes,
        "recollages": [
            {
                "de": int(morceaux.track_id[a]),
                "fin_image": int(morceaux.fin[a]),
                "vers": int(morceaux.track_id[b]),
                "debut_image": int(morceaux.debut[b]),
            }
            for a, b in sorted(suivant.items(), key=lambda x: morceaux.fin[x[0]])
        ],
        "trajectoires_avant": int(pred.track_id.nunique()),
        "trajectoires_apres": int(corrige.track_id.nunique()),
    }

    if gt:
        frames = sorted(tout.frame.unique())
        g = charger_gt(gt, sequence, frames)
        sans_arbitres = pred[pred.track_id.isin(pistes.index[~pistes.role.isin(ROLES_ARBITRES)])]
        decoupe_seule = sans_arbitres.assign(track_id=sans_arbitres.morceau)
        iou = cfg.evaluation.seuil_iou
        resume["evaluation"] = {
            "1_suivi_brut": evaluer(g, pred, frames, iou),
            "2_sans_arbitres": evaluer(g, sans_arbitres, frames, iou),
            "3_decoupe_seule": evaluer(g, decoupe_seule, frames, iou),
            "4_decoupe_et_recollage": evaluer(g, corrige, frames, iou),
        }
    json.dump(resume, open(dossier / "resume_correction.json", "w"), indent=2, ensure_ascii=False)
    ecrire_manifest(
        dossier,
        "correction",
        {"correction": cfg.en_dict()["correction"], "equipes": cfg.en_dict()["equipes"]},
        {"video": {"chemin": str(video), "sha256": empreinte(video)}},
        time.time() - t0,
    )
    log.info(
        "Correction : %d coupes, %d recollages, %d → %d trajectoires",
        len(coupes),
        len(suivant),
        resume["trajectoires_avant"],
        resume["trajectoires_apres"],
    )
    return resume
