"""Prototype : détection YOLO en pleine résolution, masque du terrain et suivi ByteTrack.

Étapes 1 et 2 du plan (docs/07-analyse-video-test.md) sur un extrait de la vidéo :
  1. calibration : passage pixels -> mètres grâce aux points clés du terrain ;
  2. détection des personnes (YOLO) puis filtre : on garde celles dont les pieds sont sur le terrain ;
  3. suivi ByteTrack : un identifiant par joueur d'une image à l'autre ;
  4. sorties : vidéo annotée, tableau des trajectoires (pixels et mètres), et évaluation
     par rapport aux annotations si elles sont fournies.

Usage (depuis le dossier models/, où sont les poids YOLO) :
    cd models && ../.venv/bin/python -I ../scripts/prototype_suivi.py \
        --video ../data/raw/soccertrack_v2/videos/117093.mp4 \
        --keypoints ../data/raw/soccertrack_v2_officiel/raw/117093/117093_keypoints.json \
        --debut 0 --duree 30 --sortie ../data/output/prototype_117093 \
        --gt ../data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import supervision as sv
import torch
import torchvision
from scipy.interpolate import RBFInterpolator
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

LONGUEUR, LARGEUR = 105.0, 68.0  # dimensions du terrain en mètres
CONF_MIN = 0.1  # seuil de confiance des détections YOLO gardées (et mises en cache)


# ---------------------------------------------------------------- cache des détections
def ecrire_cache(chemin, detections, reglages, derniere_image):
    """Enregistre les détections brutes (avant tout filtre) avec les réglages qui les ont produites."""
    detections.to_parquet(chemin, index=False)
    json.dump({**reglages, "derniere_image": int(derniere_image)},
              open(Path(chemin).with_suffix(".json"), "w"), indent=2, ensure_ascii=False)


def lire_cache(chemin, reglages):
    """Détections du cache, ou None s'il n'existe pas. Erreur si les réglages ont changé."""
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    meta = json.load(open(chemin.with_suffix(".json")))
    differents = {k: (meta.get(k), v) for k, v in reglages.items() if meta.get(k) != v}
    if differents:
        raise SystemExit("Le cache %s a été produit avec d'autres réglages %s. Relancer avec --recalculer."
                         % (chemin, differents))
    detections = pd.read_parquet(chemin)
    detections.attrs["derniere_image"] = meta["derniere_image"]
    return detections


# ---------------------------------------------------------------- calibration
class Calibration:
    """Conversion pixels <-> mètres à partir des points clés du terrain.

    Le panorama est assemblé à partir de plusieurs caméras : une seule homographie
    ne suffit pas. On utilise une interpolation « thin plate spline » qui suit la
    déformation et extrapole correctement quelques mètres au-delà des lignes.
    """

    def __init__(self, chemin):
        kp = json.load(open(chemin))
        self.terrain = np.array([[float(a) for a in k.strip("()").split(",")] for k in kp])
        self.image = np.array(list(kp.values()), dtype=float)
        self.vers_metres = RBFInterpolator(self.image, self.terrain, kernel="thin_plate_spline")
        self.vers_pixels = RBFInterpolator(self.terrain, self.image, kernel="thin_plate_spline")

    def erreur_validation_croisee(self):
        """Erreur moyenne (en mètres) quand on prédit chaque point sans l'utiliser."""
        erreurs = []
        for i in range(len(self.image)):
            garde = np.arange(len(self.image)) != i
            f = RBFInterpolator(self.image[garde], self.terrain[garde], kernel="thin_plate_spline")
            erreurs.append(np.linalg.norm(f(self.image[i:i + 1])[0] - self.terrain[i]))
        return float(np.mean(erreurs)), float(np.max(erreurs))

    def contour_terrain(self, pas=1.0):
        """Polygone des lignes de touche et de but, en pixels."""
        xs, ys = np.arange(0, LONGUEUR + pas, pas), np.arange(0, LARGEUR + pas, pas)
        bord = np.concatenate([
            np.c_[xs, np.full_like(xs, LARGEUR)],          # touche proche de la caméra
            np.c_[np.full_like(ys, LONGUEUR), ys[::-1]],   # ligne de but droite
            np.c_[xs[::-1], np.zeros_like(xs)],            # touche du fond
            np.c_[np.zeros_like(ys), ys],                  # ligne de but gauche
        ])
        return self.vers_pixels(bord).astype(np.int32)


# ---------------------------------------------------------------- évaluation
def appariements(gt_xyxy, pred_xyxy, seuil=0.5):
    """Appariement optimal (algorithme hongrois) entre boîtes annotées et prédites."""
    if len(gt_xyxy) == 0 or len(pred_xyxy) == 0:
        return []
    iou = torchvision.ops.box_iou(torch.tensor(gt_xyxy), torch.tensor(pred_xyxy)).numpy()
    lignes, colonnes = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(lignes, colonnes) if iou[i, j] >= seuil]


def evaluer(gt, pred, frames, seuil=0.5):
    gt_par_image = {f: g for f, g in gt.groupby("frame")}
    pred_par_image = {f: p for f, p in pred.groupby("frame")}
    n_gt = n_pred = n_ok = 0
    paires = []
    for f in frames:
        g = gt_par_image.get(f, gt.iloc[:0])
        p = pred_par_image.get(f, pred.iloc[:0])
        n_gt += len(g); n_pred += len(p)
        for i, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy(), seuil):
            n_ok += 1
            paires.append((f, int(g.track_id.iloc[i]), int(p.track_id.iloc[j])))
    paires = pd.DataFrame(paires, columns=["frame", "gt_id", "pred_id"])

    # Identité : chaque joueur annoté reçoit au plus un identifiant prédit (affectation globale).
    compte = paires.groupby(["gt_id", "pred_id"]).size().unstack(fill_value=0)
    l, c = linear_sum_assignment(-compte.to_numpy())
    idtp = int(compte.to_numpy()[l, c].sum())

    # Changements d'identifiant : le joueur annoté passe d'un identifiant prédit à un autre.
    changements, ids_par_joueur = 0, []
    for _, s in paires.sort_values("frame").groupby("gt_id"):
        ids = s.pred_id.to_numpy()
        changements += int((ids[1:] != ids[:-1]).sum())
        ids_par_joueur.append(len(set(ids)))

    return {
        "images": len(frames),
        "rappel_detection": n_ok / n_gt,
        "personnes_en_trop_par_image": (n_pred - n_ok) / len(frames),
        "rappel_identite_IDR": idtp / n_gt,
        "IDF1_toutes_personnes": 2 * idtp / (n_gt + n_pred),
        "changements_identifiant": changements,
        "identifiants_par_joueur_moyenne": float(np.mean(ids_par_joueur)),
        "identifiants_par_joueur_max": int(np.max(ids_par_joueur)),
    }


def charger_gt(chemin, sequence, frames):
    t = pq.read_table(chemin, columns=["sequence", "frame", "track_id", "x", "y", "w", "h"],
                      filters=[("sequence", "=", sequence), ("frame", ">=", frames[0]), ("frame", "<=", frames[-1])])
    gt = pd.DataFrame({c: t[c].to_numpy() for c in ["frame", "track_id", "x", "y", "w", "h"]})
    return gt.assign(x1=gt.x, y1=gt.y, x2=gt.x + gt.w, y2=gt.y + gt.h)


# ---------------------------------------------------------------- filtre des trajectoires
def filtrer_pistes(pred, fps, duree_min_s=1.0, part_min_sur_terrain=0.6, marge_stricte=0.5):
    """Garde une trajectoire si elle dure assez longtemps et reste surtout sur le terrain.

    Au fond du terrain, 1 pixel vaut environ 0,5 m en profondeur : un filtre image par
    image ne distingue pas un joueur sur la ligne d'un remplaçant assis 1 m derrière.
    Sur toute la trajectoire, la différence est nette : le banc reste dehors, alors
    qu'un joueur ne sort que pour une touche ou un corner.
    """
    m = marge_stricte
    dedans = ((pred.X_m >= -m) & (pred.X_m <= LONGUEUR + m) & (pred.Y_m >= -m) & (pred.Y_m <= LARGEUR + m))
    stats = pred.assign(dedans=dedans).groupby("track_id").agg(n=("frame", "size"), part=("dedans", "mean"))
    garde = stats[(stats.n >= duree_min_s * fps) & (stats.part >= part_min_sur_terrain)].index
    return pred.assign(garde=pred.track_id.isin(garde)), stats


# ---------------------------------------------------------------- programme principal
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", required=True)
    a.add_argument("--keypoints", required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--debut", type=float, default=0)
    a.add_argument("--duree", type=float, default=30)
    a.add_argument("--modele", default="yolo11m.pt")
    a.add_argument("--imgsz", type=int, default=4096)
    a.add_argument("--marge", type=float, default=6.0, help="mètres tolérés au-delà des lignes (filtre grossier). 6 m : un joueur va chercher le ballon jusqu à 5 m dehors pour une touche")
    a.add_argument("--gt")
    a.add_argument("--sequence")
    a.add_argument("--detections", help="cache des détections YOLO (par défaut <sortie>/detections.parquet). "
                                         "S'il existe et correspond aux mêmes réglages, YOLO n'est pas relancé")
    a.add_argument("--recalculer", action="store_true", help="ignore le cache et relance YOLO")
    a.add_argument("--sans-video", action="store_true", help="n'écrit pas la vidéo annotée")
    args = a.parse_args()
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    cache = Path(args.detections) if args.detections else sortie / "detections.parquet"

    calib = Calibration(args.keypoints)
    moy, mx = calib.erreur_validation_croisee()
    print("Calibration : %d points, erreur de validation croisée %.2f m en moyenne (max %.2f m)" % (len(calib.image), moy, mx))

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(round(args.debut * fps))
    frames = list(range(f0, f0 + int(round(args.duree * fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    # Passe 1 : détection (ou lecture du cache), filtre grossier par position, suivi.
    reglages = {"video": Path(args.video).name, "modele": args.modele, "imgsz": args.imgsz, "conf": CONF_MIN,
                "debut_image": frames[0], "nb_images": len(frames)}
    detections = None if args.recalculer else lire_cache(cache, reglages)
    if detections is not None:
        print("Détections lues dans le cache %s" % cache)
        frames = [f for f in frames if f <= detections.attrs["derniere_image"]]
        par_image = {f: d for f, d in detections.groupby("frame")}
    else:
        model = YOLO(args.modele)
        nouvelles = []
    tracker = sv.ByteTrack(track_activation_threshold=0.25, lost_track_buffer=60,
                           minimum_matching_threshold=0.8, frame_rate=fps, minimum_consecutive_frames=3)
    lignes, temps = [], {"lecture": 0.0, "detection": 0.0, "filtre_suivi": 0.0}
    t_debut = time.time()
    for n, f in enumerate(frames):
        t = time.time()
        if detections is not None:
            d = par_image.get(f, detections.iloc[:0])
            det = sv.Detections(xyxy=d[["x1", "y1", "x2", "y2"]].to_numpy(np.float32).reshape(-1, 4),
                                confidence=d.conf.to_numpy(np.float32), class_id=d.classe.to_numpy(np.int64))
        else:
            ok, img = cap.read()
            if not ok:
                frames = frames[:n]
                break
            temps["lecture"] += time.time() - t

            t = time.time()
            r = model.predict(img, imgsz=args.imgsz, conf=CONF_MIN, classes=[0], device="mps", verbose=False)[0]
            det = sv.Detections.from_ultralytics(r)
            det = sv.Detections(xyxy=det.xyxy, confidence=det.confidence, class_id=det.class_id)
            nouvelles.append(pd.DataFrame({"frame": np.full(len(det), f, np.int64),
                                           "x1": det.xyxy[:, 0], "y1": det.xyxy[:, 1],
                                           "x2": det.xyxy[:, 2], "y2": det.xyxy[:, 3],
                                           "conf": det.confidence, "classe": det.class_id}))
        temps["detection"] += time.time() - t

        t = time.time()
        if len(det):
            metres = calib.vers_metres(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            m = args.marge
            det = det[(metres[:, 0] >= -m) & (metres[:, 0] <= LONGUEUR + m) &
                      (metres[:, 1] >= -m) & (metres[:, 1] <= LARGEUR + m)]
        det = tracker.update_with_detections(det)
        if len(det):
            xy = calib.vers_metres(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            for (x1, y1, x2, y2), tid, c, (X, Y) in zip(det.xyxy, det.tracker_id, det.confidence, xy):
                lignes.append((f, int(tid), x1, y1, x2, y2, float(c), X, Y))
        temps["filtre_suivi"] += time.time() - t
        if n % 125 == 0:
            print("  passe 1 : image %d/%d (%.0f s)" % (n, len(frames), time.time() - t_debut), flush=True)
    t_passe1 = time.time() - t_debut
    if detections is None:
        ecrire_cache(cache, pd.concat(nouvelles, ignore_index=True), reglages, frames[-1])
        print("Détections enregistrées dans %s" % cache)

    # Filtre des trajectoires sur toute leur durée.
    pred = pd.DataFrame(lignes, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "X_m", "Y_m"])
    pred, stats = filtrer_pistes(pred, fps)
    pred.to_parquet(sortie / "trajectoires.parquet", index=False)

    if not args.sans_video:
        # Passe 2 : vidéo annotée. Couleur : trajectoire gardée. Gris : trajectoire écartée.
        t = time.time()
        contour = calib.contour_terrain()
        ellipses = sv.EllipseAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
        etiquettes = sv.LabelAnnotator(text_position=sv.Position.BOTTOM_CENTER, text_scale=0.5,
                                       text_thickness=1, text_padding=2, color_lookup=sv.ColorLookup.TRACK)
        ecartees = sv.BoxAnnotator(color=sv.Color.from_hex("#9e9e9e"), thickness=1, color_lookup=sv.ColorLookup.INDEX)
        video_out = imageio_ffmpeg.write_frames(
            str(sortie / "suivi.mp4"), (W, H), pix_fmt_in="bgr24", fps=fps, codec="libx264", quality=None,
            macro_block_size=8, ffmpeg_log_level="error",
            output_params=["-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"])
        video_out.send(None)
        par_image = {f: p for f, p in pred.groupby("frame")}
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for n, f in enumerate(frames):
            ok, img = cap.read()
            p = par_image.get(f, pred.iloc[:0])
            def vers_sv(q):
                return sv.Detections(xyxy=q[["x1", "y1", "x2", "y2"]].to_numpy(), tracker_id=q.track_id.to_numpy())
            g, e = vers_sv(p[p.garde]), vers_sv(p[~p.garde])
            cv2.polylines(img, [contour], True, (0, 255, 255), 1, cv2.LINE_AA)
            img = ecartees.annotate(img, e)
            img = ellipses.annotate(img, g)
            img = etiquettes.annotate(img, g, labels=["%d" % i for i in g.tracker_id])
            cv2.putText(img, "t=%.1fs  joueurs suivis: %d  (gris: ecartes)" % (f / fps, len(g)), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            video_out.send(np.ascontiguousarray(img))
            if n == len(frames) // 2:
                cv2.imwrite(str(sortie / "apercu_milieu.jpg"), img)
        video_out.close()
        temps["video_annotee"] = time.time() - t
    cap.release()

    resume = {"video": args.video, "images": len(frames), "debut_s": args.debut, "duree_s": len(frames) / fps,
              "modele": args.modele, "imgsz": args.imgsz, "marge_m": args.marge,
              "calibration_erreur_moyenne_m": moy,
              "trajectoires_creees": int(pred.track_id.nunique()),
              "trajectoires_gardees": int(pred[pred.garde].track_id.nunique()),
              "temps_passe1_par_image_s": t_passe1 / len(frames),
              "temps_par_etape_s": {k: round(v, 1) for k, v in temps.items()}}
    if args.gt:
        gt = charger_gt(args.gt, args.sequence, frames)
        resume["evaluation_avant_filtre"] = evaluer(gt, pred, frames)
        resume["evaluation_apres_filtre"] = evaluer(gt, pred[pred.garde], frames)
    json.dump(resume, open(sortie / "resume.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(resume, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
