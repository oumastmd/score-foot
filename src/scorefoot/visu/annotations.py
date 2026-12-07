"""Sorties visuelles : vidéos annotées et planche de vignettes. Aucun calcul ici."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from scorefoot.io.video import ouvrir_ecriture

# Couleurs d'affichage (BGR).
COULEURS = {"A": (255, 160, 0), "B": (0, 0, 255), "arbitre": (0, 255, 255), "inconnu": (160, 160, 160)}


def video_suivi(video, pred: pd.DataFrame, frames, contour: np.ndarray, fps: float, chemin, apercu) -> None:
    """Vidéo du suivi brut : trajectoires gardées en couleur, écartées en gris, contour du terrain."""
    cap = cv2.VideoCapture(str(video))
    largeur, hauteur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ellipses = sv.EllipseAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
    etiquettes = sv.LabelAnnotator(
        text_position=sv.Position.BOTTOM_CENTER,
        text_scale=0.5,
        text_thickness=1,
        text_padding=2,
        color_lookup=sv.ColorLookup.TRACK,
    )
    ecartees = sv.BoxAnnotator(color=sv.Color.from_hex("#9e9e9e"), thickness=1, color_lookup=sv.ColorLookup.INDEX)
    sortie = ouvrir_ecriture(chemin, largeur, hauteur, fps)
    par_image = {f: p for f, p in pred.groupby("frame")}

    def vers_sv(q):
        return sv.Detections(xyxy=q[["x1", "y1", "x2", "y2"]].to_numpy(), tracker_id=q.track_id.to_numpy())

    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    for n, f in enumerate(frames):
        _, img = cap.read()
        p = par_image.get(f, pred.iloc[:0])
        g, e = vers_sv(p[p.garde]), vers_sv(p[~p.garde])
        cv2.polylines(img, [contour], True, (0, 255, 255), 1, cv2.LINE_AA)
        img = ecartees.annotate(img, e)
        img = ellipses.annotate(img, g)
        img = etiquettes.annotate(img, g, labels=["%d" % i for i in g.tracker_id])
        cv2.putText(
            img,
            "t=%.1fs  joueurs suivis: %d  (gris: ecartes)" % (f / fps, len(g)),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        sortie.send(np.ascontiguousarray(img))
        if n == len(frames) // 2:
            cv2.imwrite(str(apercu), img)
    sortie.close()
    cap.release()


def planche(video, pred: pd.DataFrame, pistes: pd.DataFrame, chemin, hauteur: int = 110) -> None:
    """Une vignette par trajectoire (image du milieu), rangées par équipe et par rôle."""
    cap = cv2.VideoCapture(str(video))
    lignes = []
    for (equipe, role), groupe in pistes.sort_values("X").groupby(["equipe", "role"], sort=True):
        vignettes = []
        for tid, _ in groupe.iterrows():
            q = pred[pred.track_id == tid]
            d = q.iloc[len(q) // 2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(d.frame))
            _, img = cap.read()
            m = 6
            crop = img[max(int(d.y1) - m, 0) : int(d.y2) + m, max(int(d.x1) - m, 0) : int(d.x2) + m]
            crop = cv2.resize(crop, (max(int(crop.shape[1] * hauteur / crop.shape[0]), 1), hauteur))
            crop = cv2.copyMakeBorder(crop, 0, 22, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
            cv2.putText(crop, str(tid), (3, hauteur + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            vignettes.append(crop)
        titre = np.full((hauteur + 22, 230, 3), 40, np.uint8)
        cv2.putText(
            titre,
            "%s / %s" % (equipe, role),
            (5, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COULEURS.get(equipe, (255, 255, 255)),
            2,
        )
        cv2.putText(titre, "%d trajectoires" % len(groupe), (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        lignes.append(np.hstack([titre] + vignettes))
    cap.release()
    largeur = max(ligne.shape[1] for ligne in lignes)
    lignes = [
        cv2.copyMakeBorder(ligne, 2, 2, 0, largeur - ligne.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
        for ligne in lignes
    ]
    cv2.imwrite(str(chemin), np.vstack(lignes))


def video_equipes(video, pred: pd.DataFrame, pistes: pd.DataFrame, chemin, apercu) -> None:
    """Vidéo annotée par équipe : bleu pour A, rouge pour B, jaune pour les arbitres."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    largeur, hauteur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = sorted(pred.frame.unique())
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    sortie = ouvrir_ecriture(chemin, largeur, hauteur, fps)
    par_image = {f: p for f, p in pred.groupby("frame")}
    for f in range(frames[0], frames[-1] + 1):
        ok, img = cap.read()
        if not ok:
            break
        p = par_image.get(f, pred.iloc[:0])
        compte = {"A": 0, "B": 0}
        for d in p.itertuples():
            info = pistes.loc[d.track_id]
            couleur = COULEURS.get(info.equipe, COULEURS["inconnu"])
            centre = (int((d.x1 + d.x2) / 2), int(d.y2))
            axes = (int((d.x2 - d.x1) * 0.7), int(0.35 * (d.x2 - d.x1) * 0.7))
            cv2.ellipse(img, centre, axes, 0, -45, 235, couleur, 2, cv2.LINE_AA)
            etiquettes = {"gardien": "G", "arbitre": "ARB", "arbitre_assistant": "AA", "hors_jeu": "HJ"}
            etiquette = etiquettes.get(info.role, str(d.track_id))
            cv2.putText(
                img,
                etiquette,
                (centre[0] - 10, centre[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                couleur,
                1,
                cv2.LINE_AA,
            )
            if info.equipe in compte:
                compte[info.equipe] += 1
        cv2.putText(
            img,
            "t=%.1fs  equipe A (bleu): %d   equipe B (rouge): %d" % (f / fps, compte["A"], compte["B"]),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        sortie.send(np.ascontiguousarray(img))
        if f == frames[len(frames) // 2]:
            cv2.imwrite(str(apercu), img)
    sortie.close()
    cap.release()
