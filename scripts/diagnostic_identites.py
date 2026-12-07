"""Diagnostic des changements d'identifiant (phase 4.5) : où et pourquoi un joueur annoté change de piste.

Pour chaque joueur annoté, on suit la piste corrigée qui lui est appariée (IoU ≥ 0,5) image par image.
Chaque changement est classé :
  - échange    : la nouvelle piste existait déjà (elle suivait un autre joueur) ;
  - fragment   : la nouvelle piste apparaît pour la première fois (l'ancienne a été perdue) ;
  - reprise    : retour à une piste déjà portée par ce joueur.
On note le trou (images sans appariement entre les deux), la même équipe ou non, et la distance au joueur
annoté le plus proche (contact : moins de 2 m en pixels convertis ≈ 60 px au centre, donnée brute en pixels).

    .venv/bin/python scripts/diagnostic_identites.py data/output/validation/118575_t0 118575
"""

import sys

import numpy as np
import pandas as pd

from scorefoot.evaluation.metriques import appariements, iou
from scorefoot.io.soccertrack import charger_gt

GT = "data/raw/soccertrack_v2/annotations/boxes.parquet"


def changements(dossier: str, sequence: str) -> tuple[pd.DataFrame, dict]:
    pred = pd.read_parquet(f"{dossier}/trajectoires_corrigees.parquet")
    frames = sorted(pred.frame.unique())
    gt = charger_gt(GT, sequence, frames)
    gt_f = dict(tuple(gt.groupby("frame")))
    pred_f = dict(tuple(pred.groupby("frame")))
    premiere = pred.groupby("track_id").frame.min().to_dict()
    equipe = pred.groupby("track_id").equipe.first().to_dict() if "equipe" in pred else {}
    dernier, vus, lignes = {}, {}, []
    n_gt = n_ok = 0
    for f in frames:
        g, p = gt_f.get(f), pred_f.get(f)
        if g is None:
            continue
        n_gt += len(g)
        if p is None:
            continue
        centres = np.c_[(g.x1 + g.x2) / 2, g.y2].astype(float)
        for i, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy()):
            n_ok += 1
            joueur, tid = int(g.track_id.iloc[i]), int(p.track_id.iloc[j])
            vus.setdefault(joueur, set())
            if joueur in dernier and dernier[joueur][0] != tid:
                ancien, f_ancien = dernier[joueur]
                d = np.hypot(*(centres - centres[i]).T)
                d[i] = np.inf
                m = iou(g[["x1", "y1", "x2", "y2"]].to_numpy()[[i]], g[["x1", "y1", "x2", "y2"]].to_numpy())[0]
                m[i] = 0
                if tid in vus[joueur]:
                    genre = "reprise"
                elif premiere[tid] < f_ancien - 5 or premiere[tid] < f - 5:
                    genre = "échange"
                else:
                    genre = "fragment"
                lignes.append({"image": f, "joueur": joueur, "de": ancien, "vers": tid, "genre": genre,
                               "trou_images": f - f_ancien - 1, "meme_equipe": equipe.get(ancien) == equipe.get(tid),
                               "voisin_px": round(float(d.min()), 0),
                               "iou_voisin": round(float(m.max()), 2)})  # fmt: skip
            vus[joueur].add(tid)
            dernier[joueur] = (tid, f)
    return pd.DataFrame(lignes), {"boites_gt": n_gt, "appariees": n_ok}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    c, s = changements(sys.argv[1], sys.argv[2])
    print(s)
    if len(c):
        print(c.to_string(index=False))
        print(c.genre.value_counts().to_dict())
        print("même équipe :", int(c.meme_equipe.sum()), "/", len(c))
        print("boîte annotée qui chevauche une autre (IoU > 0,1) :", int((c.iou_voisin > 0.1).sum()))
        print("retour à l'ancienne piste en ≤ 10 images :", int(((c.genre == "reprise") & (c.trou_images <= 10)).sum()))
        print("trou > 10 images :", int((c.trou_images > 10).sum()))
