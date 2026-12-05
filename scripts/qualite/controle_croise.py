"""Contrôle qualité croisé : notre modèle (RF-DETR), YOLO11x et les annotations humaines.

⚠️ Outil INTERNE (règles dans docs/12-controle-qualite-yolo.md) : YOLO (AGPL-3.0) ne sert qu'à
SIGNALER des désaccords pour une revue humaine. Aucune sortie de YOLO n'est écrite dans des
annotations, des données d'entraînement ou des modèles. Ce code n'est jamais importé par le
paquet `scorefoot`.

Pour chaque image échantillonnée des extraits de référence (personnes sur le terrain seulement) :
  A. joueur annoté, trouvé par YOLO, manqué par RF-DETR  → angle mort de notre modèle
  B. joueur annoté, manqué par les deux                  → cas difficile ou annotation à vérifier
  C. personne vue par les deux, non annotée              → souvent un arbitre, sinon annotation manquante
  D. détection de RF-DETR seule (ni annotée, ni vue par YOLO) → probable fausse détection

Sorties dans data/qualite/<date>/ : alertes.csv, planche_<A-D>.jpg, resume.json,
corrections_a_remplir.csv (à compléter À LA MAIN après vérification visuelle).

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/qualite/controle_croise.py [--pas-images 25] [--seuil 0.25]
"""

import argparse
import json
from datetime import date

import cv2
import numpy as np
import pandas as pd

from scorefoot.config import RACINE, charger_config
from scorefoot.etapes.suivi import creer_detecteur
from scorefoot.evaluation.metriques import appariements
from scorefoot.geometrie.calibration import Calibration
from scorefoot.io.soccertrack import charger_gt
from scorefoot.regression import EXTRAITS, GT, Extrait
from scorefoot.suivi.filtres import sur_terrain

NOTRE_MODELE = {"moteur": "rfdetr", "rfdetr_tuile_px": 1088, "rfdetr_demi_precision": True}
YOLO_CONTROLE = {"moteur": "ultralytics", "modele": "models/yolo11x.pt"}  # AGPL : contrôle interne uniquement
TYPES = {
    "A": "angle mort de notre modèle (annoté, vu par YOLO, manqué par RF-DETR)",
    "B": "manqué par les deux détecteurs (annoté)",
    "C": "vu par les deux, absent des annotations",
    "D": "détection isolée de RF-DETR",
}
COULEURS = {"annotation": (0, 255, 0), "rfdetr": (255, 160, 0), "yolo": (0, 0, 255)}


def sur_le_terrain(d: pd.DataFrame, calib: Calibration, seuil: float) -> np.ndarray:
    d = d[d.conf >= seuil]
    boites = d[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
    if not len(boites):
        return boites.reshape(0, 4)
    pieds = np.c_[(boites[:, 0] + boites[:, 2]) / 2, boites[:, 3]]
    return boites[sur_terrain(calib.vers_metres(pieds), 105, 68, 6.0)]


def non_apparies(a: np.ndarray, b: np.ndarray, seuil_iou: float) -> np.ndarray:
    """Indices des boîtes de `a` sans correspondant dans `b`."""
    pris = {i for i, _ in appariements(a, b, seuil_iou)}
    return np.array([i for i in range(len(a)) if i not in pris], dtype=int)


def comparer_image(gt, rf, yo, seuil_iou):
    """Alertes (type, boîte) d'une image."""
    alertes = []
    gt_manque_rf = set(non_apparies(gt, rf, seuil_iou).tolist())
    gt_manque_yo = set(non_apparies(gt, yo, seuil_iou).tolist())
    for i in sorted(gt_manque_rf - gt_manque_yo):
        alertes.append(("A", gt[i]))
    for i in sorted(gt_manque_rf & gt_manque_yo):
        alertes.append(("B", gt[i]))
    rf_sans_gt = non_apparies(rf, gt, seuil_iou)
    if len(rf_sans_gt):
        candidats = rf[rf_sans_gt]
        avec_yolo = {i for i, _ in appariements(candidats, yo, seuil_iou)}
        for i, boite in enumerate(candidats):
            alertes.append(("C" if i in avec_yolo else "D", boite))
    return alertes


def vignette(img, boite, gt, rf, yo, titre, taille=(300, 220)):
    """Recadrage autour de l'alerte : annotations en vert, RF-DETR en bleu, YOLO en rouge."""
    cx, cy = int((boite[0] + boite[2]) / 2), int((boite[1] + boite[3]) / 2)
    x0, y0 = max(cx - 110, 0), max(cy - 80, 0)
    x1, y1 = min(x0 + 220, img.shape[1]), min(y0 + 160, img.shape[0])
    zone = img.copy()
    for nom, boites, ep in [("annotation", gt, 3), ("rfdetr", rf, 2), ("yolo", yo, 1)]:
        for b in boites:
            cv2.rectangle(zone, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COULEURS[nom], ep)
    cv2.rectangle(zone, (int(boite[0]) - 4, int(boite[1]) - 4), (int(boite[2]) + 4, int(boite[3]) + 4),
                  (255, 255, 255), 1)  # fmt: skip
    crop = cv2.resize(zone[y0:y1, x0:x1], taille)
    cv2.rectangle(crop, (0, 0), (taille[0], 18), (0, 0, 0), -1)
    cv2.putText(crop, titre, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def planche(vignettes, chemin, par_ligne=5, maximum=60):
    if not vignettes:
        return
    vignettes = vignettes[:maximum]
    vide = np.zeros_like(vignettes[0])
    lignes = [vignettes[i : i + par_ligne] for i in range(0, len(vignettes), par_ligne)]
    lignes = [np.hstack(lg + [vide] * (par_ligne - len(lg))) for lg in lignes]
    cv2.imwrite(str(chemin), np.vstack(lignes))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pas-images", type=int, default=25, help="une image sur N (25 = une par seconde)")
    a.add_argument("--seuil", type=float, default=0.25, help="score minimal des détections comparées")
    a.add_argument("--seuil-iou", type=float, default=0.5)
    args = a.parse_args()
    sortie = RACINE / "data/qualite" / date.today().isoformat()
    sortie.mkdir(parents=True, exist_ok=True)

    detecteurs = {
        "rfdetr": creer_detecteur(charger_config(modifications={"detection": NOTRE_MODELE})),
        "yolo": creer_detecteur(charger_config(modifications={"detection": YOLO_CONTROLE})),
    }
    lignes, vignettes = [], {t: [] for t in TYPES}
    n_images = n_gt = 0
    for texte in EXTRAITS:
        x = Extrait.depuis_texte(texte)
        calib = Calibration.depuis_points_cles(x.points_cles)
        cap = cv2.VideoCapture(str(x.video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        f0 = int(round(x.debut_s * fps))
        frames = list(range(f0, f0 + int(30 * fps), args.pas_images))
        gts = charger_gt(GT, x.sequence, frames)
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            _, img = cap.read()
            rf = sur_le_terrain(detecteurs["rfdetr"].detecter(img), calib, args.seuil)
            yo = sur_le_terrain(detecteurs["yolo"].detecter(img), calib, args.seuil)
            gt = gts[gts.frame == f][["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
            n_images, n_gt = n_images + 1, n_gt + len(gt)
            for type_, boite in comparer_image(gt, rf, yo, args.seuil_iou):
                ident = "%s-%04d" % (type_, len(lignes) + 1)
                lignes.append({"alerte": ident, "type": type_, "extrait": x.nom, "sequence": x.sequence, "frame": f,
                               "temps_dans_extrait_s": round((f - f0) / fps, 2),
                               "x1": round(boite[0], 1), "y1": round(boite[1], 1),
                               "x2": round(boite[2], 1), "y2": round(boite[3], 1)})  # fmt: skip
                vignettes[type_].append(
                    vignette(img, boite, gt, rf, yo, "%s %s t=%.1fs" % (ident, x.nom, (f - f0) / fps))
                )
        cap.release()
        print("%s : %d images contrôlées" % (x.nom, len(frames)), flush=True)

    alertes = pd.DataFrame(lignes)
    alertes.to_csv(sortie / "alertes.csv", index=False)
    for t in TYPES:
        planche(vignettes[t], sortie / ("planche_%s.jpg" % t))
    corrections = alertes[alertes.type.isin(["A", "B", "C"])][["alerte", "type", "extrait", "frame"]].assign(
        decision="", commentaire="", verifie_par="", date_verification=""
    )
    corrections.to_csv(sortie / "corrections_a_remplir.csv", index=False)
    compte = alertes.type.value_counts().reindex(list(TYPES), fill_value=0)
    resume = {
        "date": date.today().isoformat(),
        "images": n_images,
        "joueurs_annotes": n_gt,
        "alertes": {
            t: {"nombre": int(compte[t]), "par_image": round(compte[t] / n_images, 2), "sens": TYPES[t]} for t in TYPES
        },  # fmt: skip
        "parametres": {
            "pas_images": args.pas_images,
            "seuil": args.seuil,
            "seuil_iou": args.seuil_iou,
            "notre_modele": NOTRE_MODELE,
            "controle": YOLO_CONTROLE,
        },  # fmt: skip
        "rappel": "Aucune sortie de YOLO ne doit être copiée dans des annotations "
        "(voir docs/12-controle-qualite-yolo.md)",
    }
    json.dump(resume, open(sortie / "resume.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(resume["alertes"], indent=2, ensure_ascii=False))
    print("Sorties : %s" % sortie.relative_to(RACINE))


if __name__ == "__main__":
    main()
