"""Vidéo de contrôle du suivi : identifiants bien visibles et changements d'identifiant signalés.

À partir des sorties du pipeline (trajectoires_corrigees.parquet ou trajectoires.parquet) et
des annotations de référence, on repère chaque moment où un joueur annoté passe d'un
identifiant à un autre, puis on produit :
- `controle.mp4` : identifiants en gros, colorés par équipe ; chaque changement est
  entouré en rouge pendant 2 s avec « ID a → b » ; compteur en haut à gauche ;
- `controle_changements.csv` : la liste horodatée des changements ;
- `controle_planche.jpg` : pour chaque changement, l'image juste avant et juste après.

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/video_validation.py --video data/raw/soccertrack_v2/videos/117093.mp4 \
        --dossier data/output/controle_117093 \
        --gt data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
"""

import argparse

import cv2
import numpy as np
import pandas as pd

from scorefoot.evaluation.metriques import appariements
from scorefoot.io.soccertrack import charger_gt
from scorefoot.io.video import ouvrir_ecriture

COULEURS = {"A": (255, 160, 0), "B": (0, 0, 255), "arbitre": (0, 255, 255)}
ROUGE = (0, 0, 255)
DUREE_ALERTE_S = 2.0


def changements_identifiant(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Moments où un joueur annoté change d'identifiant prédit (avec la position de la boîte)."""
    paires = []
    par_image = {f: p for f, p in pred.groupby("frame")}
    for f, g in gt.groupby("frame"):
        p = par_image.get(f, pred.iloc[:0])
        for i, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy()):
            b = p.iloc[j]
            paires.append((f, int(g.track_id.iloc[i]), int(b.track_id), b.x1, b.y1, b.x2, b.y2))
    paires = pd.DataFrame(paires, columns=["frame", "joueur", "id", "x1", "y1", "x2", "y2"]).sort_values("frame")
    evenements = []
    for joueur, s in paires.groupby("joueur"):
        precedent = s.id.shift()
        for _, r in s[(precedent.notna()) & (s.id != precedent)].iterrows():
            avant = int(precedent.loc[r.name])
            evenements.append({"frame": int(r.frame), "joueur_annote": int(joueur), "id_avant": avant,
                               "id_apres": int(r.id), "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2})  # fmt: skip
    return pd.DataFrame(evenements).sort_values("frame").reset_index(drop=True) if evenements else pd.DataFrame()


def etiquette(img, texte, x, y, couleur, echelle=0.7):
    (w, h), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, echelle, 2)
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(img, texte, (x, y), cv2.FONT_HERSHEY_SIMPLEX, echelle, couleur, 2, cv2.LINE_AA)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", required=True)
    a.add_argument("--dossier", required=True, help="dossier de sortie du pipeline")
    a.add_argument("--gt", required=True)
    a.add_argument("--sequence", required=True)
    a.add_argument("--brut", action="store_true", help="contrôler le suivi brut (trajectoires.parquet)")
    args = a.parse_args()
    dossier = __import__("pathlib").Path(args.dossier)

    if args.brut:
        pred = pd.read_parquet(dossier / "trajectoires.parquet")
        pred = pred[pred.garde].assign(equipe="A")
        equipes = None
    else:
        pred = pd.read_parquet(dossier / "trajectoires_corrigees.parquet")
        equipes = pred.groupby("track_id").equipe.first()
    frames = sorted(pred.frame.unique())
    gt = charger_gt(args.gt, args.sequence, frames)
    evenements = changements_identifiant(gt, pred)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if len(evenements):
        evenements["temps_s"] = (evenements.frame / fps).round(2)
        evenements["temps_dans_extrait_s"] = ((evenements.frame - frames[0]) / fps).round(2)
    evenements.to_csv(dossier / "controle_changements.csv", index=False)
    print("%d changements d'identifiant" % len(evenements))
    if len(evenements):
        print(evenements[["temps_dans_extrait_s", "joueur_annote", "id_avant", "id_apres"]].to_string(index=False))

    # Vidéo de contrôle.
    largeur, hauteur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sortie = ouvrir_ecriture(dossier / "controle.mp4", largeur, hauteur, fps)
    par_image = {f: p for f, p in pred.groupby("frame")}
    duree_alerte = int(DUREE_ALERTE_S * fps)
    vignettes = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    for f in range(frames[0], frames[-1] + 1):
        ok, img = cap.read()
        if not ok:
            break
        brute = img.copy()
        for d in par_image.get(f, pred.iloc[:0]).itertuples():
            couleur = COULEURS.get(d.equipe if equipes is not None else "A", (255, 255, 255))
            centre = (int((d.x1 + d.x2) / 2), int(d.y2))
            cv2.ellipse(img, centre, (int((d.x2 - d.x1) * 0.7), int((d.x2 - d.x1) * 0.25)), 0, -45, 235, couleur, 2)
            etiquette(img, str(d.track_id), int(d.x1), int(d.y1) - 6, couleur, 0.6)
        if len(evenements):
            actifs = evenements[(evenements.frame <= f) & (evenements.frame > f - duree_alerte)]
            for e in actifs.itertuples():
                cx, cy = int((e.x1 + e.x2) / 2), int((e.y1 + e.y2) / 2)
                rayon = int(max(e.x2 - e.x1, e.y2 - e.y1))
                cv2.circle(img, (cx, cy), rayon, ROUGE, 3, cv2.LINE_AA)
                etiquette(img, "ID %d -> %d" % (e.id_avant, e.id_apres), cx + rayon, cy, ROUGE, 0.8)
            vus = int((evenements.frame <= f).sum())
        else:
            vus = 0
        etiquette(img, "t=%.1fs   changements d'identifiant : %d / %d" % ((f - frames[0]) / fps, vus, len(evenements)),
                  20, 45, (255, 255, 255), 1.1)  # fmt: skip
        sortie.send(np.ascontiguousarray(img))
        # Vignettes avant / après : l'image juste avant le changement et celle du changement.
        if len(evenements):
            for e in evenements[(evenements.frame == f) | (evenements.frame == f + 1)].itertuples():
                cx, cy = int((e.x1 + e.x2) / 2), int((e.y1 + e.y2) / 2)
                x0, y0 = max(cx - 150, 0), max(cy - 90, 0)
                crop = img[y0 : y0 + 180, x0 : x0 + 300].copy()
                crop = cv2.copyMakeBorder(crop, 0, 180 - crop.shape[0], 0, 300 - crop.shape[1], cv2.BORDER_CONSTANT)
                titre = "avant" if e.frame == f + 1 else "apres"
                etiquette(crop, "%s  t=%.1fs  ID %d->%d" % (titre, (e.frame - frames[0]) / fps, e.id_avant, e.id_apres),
                          5, 20, (255, 255, 255), 0.5)  # fmt: skip
                vignettes.append((e.Index, 0 if titre == "avant" else 1, cv2.resize(crop, (450, 270))))
        del brute
    sortie.close()
    cap.release()
    if vignettes:
        lignes = []
        for i in sorted({v[0] for v in vignettes}):
            paire = [v[2] for v in sorted(v for v in vignettes if v[0] == i)]
            lignes.append(np.hstack(paire if len(paire) == 2 else paire + [np.zeros_like(paire[0])]))
        cv2.imwrite(str(dossier / "controle_planche.jpg"), np.vstack(lignes[:40]))
    print("Vidéo : %s" % (dossier / "controle.mp4"))


if __name__ == "__main__":
    main()
