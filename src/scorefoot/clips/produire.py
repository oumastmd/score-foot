"""Un montage par joueur à partir d'un fichier d'actions : A1 (fenêtres), A3 (correspondance), A2 (montage).

Fichier d'actions : JSON, liste de {"joueur": identifiant de piste, "image": image de l'action, "type": texte}.
Sorties : un `.mp4` par joueur (`joueur_07.mp4` ou `joueur_07_Ali.mp4`) et `clips.json` qui liste les segments.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from scorefoot.clips import correspondance, montage, rendu
from scorefoot.config import Config
from scorefoot.io.video import infos_video

log = logging.getLogger(__name__)


def produire(
    video,
    actions: pd.DataFrame,
    sortie,
    cfg: Config,
    fichier_correspondance=None,
    trajectoires: pd.DataFrame | None = None,
) -> dict:
    """Un montage par joueur. Avec `trajectoires` (trajectoires_corrigees : frame, track_id, x1, y1, x2, y2) et un
    mode « recadre » ou « surligne », le joueur est suivi et entouré ; sinon, coupe brute du panorama."""
    infos = infos_video(video)
    corr = correspondance.lire(fichier_correspondance) if fichier_correspondance else {"fusions": [], "noms": {}}
    actions = correspondance.appliquer(actions, corr)
    if trajectoires is not None:
        trajectoires = correspondance.appliquer(trajectoires.rename(columns={"track_id": "joueur"}), corr)
    c = cfg.clips
    f = montage.fenetres(actions, infos.fps, c.avant_s, c.apres_s, infos.nb_images)
    segments = montage.fusionner(f, int(round(c.ecart_fusion_s * infos.fps)))
    sortie = Path(sortie)
    resume = {"fps": infos.fps, "actions": len(actions), "joueurs": {}}
    for joueur, q in segments.groupby("joueur"):
        nom = correspondance.nom_fichier(joueur, corr["noms"]) + ".mp4"
        if trajectoires is not None and c.mode != "panorama":
            etiquette = corr["noms"].get(int(joueur)) or "#%d" % joueur
            boites = trajectoires[trajectoires.joueur == joueur]
            fichier = rendu.rendre(video, q, boites, infos.fps, sortie / nom, c, etiquette)
        else:
            fichier = montage.monter(video, q, infos.fps, sortie / nom)
        resume["joueurs"][int(joueur)] = {
            "fichier": fichier.name,
            "segments": [{"debut": int(r.debut), "fin": int(r.fin), "types": r.types} for r in q.itertuples()],
            "duree_s": round(float((q.fin - q.debut).sum() / infos.fps), 2),
        }
    json.dump(resume, open(sortie / "clips.json", "w"), indent=2, ensure_ascii=False)
    log.info("Clips : %d joueurs, %d actions", len(resume["joueurs"]), len(actions))
    return resume


def lire_actions(chemin) -> pd.DataFrame:
    return pd.DataFrame(json.load(open(chemin)))
