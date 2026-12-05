"""Étape « suivi » : détection (ou cache), filtre du terrain, ByteTrack, filtre des trajectoires.

Sorties dans le dossier : detections_<modèle>.parquet (+ .json), trajectoires.parquet, resume.json,
manifest.json, et si demandé suivi.mp4 + apercu_milieu.jpg.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import pandas as pd

from scorefoot.config import Config
from scorefoot.detection.cache import ecrire_cache, lire_cache
from scorefoot.detection.interface import Detecteur
from scorefoot.evaluation.metriques import evaluer
from scorefoot.geometrie.calibration import Calibration
from scorefoot.io.soccertrack import charger_gt
from scorefoot.io.video import infos_video
from scorefoot.manifest import ecrire_manifest, empreinte
from scorefoot.schemas import ecrire_table, verifier
from scorefoot.suivi.en_ligne import COLONNES, SuiviEnLigne
from scorefoot.suivi.filtres import filtrer_pistes
from scorefoot.visu.annotations import video_suivi

log = logging.getLogger(__name__)


def creer_detecteur(cfg: Config) -> Detecteur:
    if cfg.detection.moteur == "rfdetr":
        from scorefoot.detection.rfdetr import DetecteurRFDETR

        return DetecteurRFDETR(cfg.detection)
    if cfg.detection.moteur == "transformers":
        from scorefoot.detection.hf_detr import DetecteurTransformers

        return DetecteurTransformers(cfg.detection)
    if cfg.detection.moteur == "ultralytics":
        from scorefoot.detection.yolo_ultralytics import DetecteurUltralytics

        return DetecteurUltralytics(cfg.detection)
    raise ValueError("Moteur de détection inconnu : %r" % cfg.detection.moteur)


def nom_modele(cfg: Config) -> str:
    """Nom court du détecteur : yolo11m, rfdetr-medium..."""
    d = cfg.detection
    if d.moteur == "ultralytics":
        return Path(d.modele).stem
    if d.moteur == "transformers":
        return d.hf_modele.split("/")[-1]
    return "rfdetr-" + d.rfdetr_taille


def fichier_cache(cfg: Config, dossier) -> Path:
    """Un cache par détecteur, pour que plusieurs détecteurs puissent coexister dans le même dossier."""
    return Path(dossier) / ("detections_%s.parquet" % nom_modele(cfg))


def reglages_du_cache(cfg: Config, video, frames) -> dict:
    """Réglages qui identifient un cache de détections : s'ils changent, le cache est refusé."""
    d = cfg.detection
    reglages = {"video": Path(video).name, "conf": d.confiance_min, "debut_image": frames[0], "nb_images": len(frames)}
    if d.moteur == "ultralytics":  # mêmes clés qu'avant l'ajout de RF-DETR : les caches existants restent valides
        return {**reglages, "modele": Path(d.modele).name, "imgsz": d.taille_image}
    if d.moteur == "transformers":
        return {
            **reglages,
            "modele": d.hf_modele,
            "tuile": [d.hf_tuile_px, d.hf_tuile_chevauchement_px],
            "taille_entree": d.hf_taille_entree,
            "demi_precision": d.hf_demi_precision,
            "fusion_tuiles": 2,
        }
    return {
        **reglages,
        "modele": "rfdetr-" + d.rfdetr_taille,
        "forme": [d.rfdetr_hauteur, d.rfdetr_largeur],
        "tuile": [d.rfdetr_tuile_px, d.rfdetr_tuile_chevauchement_px],
        "demi_precision": d.rfdetr_demi_precision,
        "fusion_tuiles": 2,  # version de la fusion : 2 = boîtes tronquées aux bords intérieurs retirées
    }


def lancer(
    video,
    points_cles,
    sortie,
    cfg: Config,
    debut_s: float = 0.0,
    duree_s: float = 30.0,
    gt=None,
    sequence: str | None = None,
    recalculer: bool = False,
    sans_video: bool = False,
    cache=None,
    detecteur: Detecteur | None = None,
) -> dict:
    """Lance l'étape. `detecteur` permet d'en fournir un autre que celui de la configuration (tests)."""
    t0 = time.time()
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    cache = Path(cache) if cache else fichier_cache(cfg, sortie)

    calib = Calibration.depuis_points_cles(points_cles)
    moy, mx = calib.erreur_validation_croisee()
    log.info(
        "Calibration : %d points, erreur de validation croisée %.2f m en moyenne (max %.2f m)",
        len(calib.image),
        moy,
        mx,
    )

    infos = infos_video(video)
    fps = infos.fps
    f0 = int(round(debut_s * fps))
    frames = list(range(f0, f0 + int(round(duree_s * fps))))

    # Passe 1 : détection (ou lecture du cache), filtre du terrain, suivi.
    reglages_cache = reglages_du_cache(cfg, video, frames)
    detections = None if recalculer else lire_cache(cache, reglages_cache)
    if detections is not None:
        log.info("Détections lues dans le cache %s", cache)
        frames = [f for f in frames if f <= detections.attrs["derniere_image"]]
        par_image = {f: d for f, d in detections.groupby("frame")}
    else:
        detecteur = detecteur or creer_detecteur(cfg)
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        nouvelles = []

    suivi = SuiviEnLigne(cfg, calib, fps)
    lignes, temps = [], {"lecture": 0.0, "detection": 0.0, "filtre_suivi": 0.0}
    t_debut = time.time()
    for n, f in enumerate(frames):
        t = time.time()
        if detections is not None:
            d = par_image.get(f, detections.iloc[:0])
        else:
            ok, img = cap.read()
            if not ok:
                frames = frames[:n]
                break
            temps["lecture"] += time.time() - t
            t = time.time()
            d = detecteur.detecter(img)
            nouvelles.append(d.assign(frame=f)[["frame", "x1", "y1", "x2", "y2", "conf", "classe"]])
        temps["detection"] += time.time() - t

        t = time.time()
        lignes += suivi.mettre_a_jour(f, d)
        temps["filtre_suivi"] += time.time() - t
        if n % 125 == 0:
            log.info("passe 1 : image %d/%d (%.0f s)", n, len(frames), time.time() - t_debut)
    t_passe1 = time.time() - t_debut
    if detections is None:
        cap.release()
        toutes = verifier(pd.concat(nouvelles, ignore_index=True), "detections", str(cache))
        ecrire_cache(cache, toutes, reglages_cache, frames[-1])
        log.info("Détections enregistrées dans %s", cache)

    # Filtre des trajectoires sur toute leur durée.
    s, t_ = cfg.suivi, cfg.terrain
    pred = pd.DataFrame(lignes, columns=COLONNES)
    pred, _ = filtrer_pistes(
        pred,
        fps,
        t_.longueur_m,
        t_.largeur_m,
        s.pistes_duree_min_s,
        s.pistes_part_min_terrain,
        s.pistes_marge_stricte_m,
    )
    ecrire_table(pred, sortie / "trajectoires.parquet", "trajectoires")

    if not sans_video:
        t = time.time()
        video_suivi(
            video,
            pred,
            frames,
            calib.contour_terrain(t_.longueur_m, t_.largeur_m),
            fps,
            sortie / "suivi.mp4",
            sortie / "apercu_milieu.jpg",
        )
        temps["video_annotee"] = time.time() - t

    resume = {
        "video": str(video),
        "images": len(frames),
        "debut_s": debut_s,
        "duree_s": len(frames) / fps,
        "modele": reglages_cache["modele"],
        "imgsz": reglages_cache.get("imgsz"),
        "marge_m": s.marge_terrain_m,
        "calibration_erreur_moyenne_m": moy,
        "trajectoires_creees": int(pred.track_id.nunique()),
        "trajectoires_gardees": int(pred[pred.garde].track_id.nunique()),
        "temps_passe1_par_image_s": t_passe1 / len(frames),
        "temps_par_etape_s": {k: round(v, 1) for k, v in temps.items()},
    }
    if gt:
        g = charger_gt(gt, sequence, frames)
        resume["evaluation_avant_filtre"] = evaluer(g, pred, frames, cfg.evaluation.seuil_iou)
        resume["evaluation_apres_filtre"] = evaluer(g, pred[pred.garde], frames, cfg.evaluation.seuil_iou)
    json.dump(resume, open(sortie / "resume.json", "w"), indent=2, ensure_ascii=False)
    ecrire_manifest(
        sortie,
        "suivi",
        {
            "detection": cfg.en_dict()["detection"],
            "suivi": cfg.en_dict()["suivi"],
            "terrain": cfg.en_dict()["terrain"],
            "debut_s": debut_s,
            "duree_s": duree_s,
            "cache_reutilise": detections is not None,
        },
        {
            "video": {"chemin": str(video), "sha256": empreinte(video)},
            "points_cles": {"chemin": str(points_cles), "sha256": empreinte(points_cles)},
        },
        time.time() - t0,
    )
    return resume
