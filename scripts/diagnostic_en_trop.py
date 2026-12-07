# ruff: noqa: E501
"""Diagnostic des personnes en trop (phase 4.5) : détections gardées qui n'ont aucune boîte annotée.

On apparie image par image (IoU ≥ 0,5) puis on décrit les boîtes non appariées de la sortie corrigée :
nombre de pistes concernées, durée, position sur le terrain (dedans / dehors), équipe.

    .venv/bin/python scripts/diagnostic_en_trop.py data/output/validation_variantes/B/118576_t0 118576
"""

import sys

import pandas as pd

from scorefoot.evaluation.metriques import appariements
from scorefoot.io.soccertrack import charger_gt

GT = "data/raw/soccertrack_v2/annotations/boxes.parquet"
LONGUEUR, LARGEUR = 105.0, 68.0


def en_trop(dossier: str, sequence: str) -> pd.DataFrame:
    pred = pd.read_parquet(f"{dossier}/trajectoires_corrigees.parquet")
    frames = sorted(pred.frame.unique())
    gt = dict(tuple(charger_gt(GT, sequence, frames).groupby("frame")))
    lignes = []
    for f, p in pred.groupby("frame"):
        g = gt.get(f)
        pris = {j for _, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy())} if g is not None else set()  # fmt: skip
        lignes.append(p.assign(apparie=[k in pris for k in range(len(p))]))
    return pd.concat(lignes)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t = en_trop(sys.argv[1], sys.argv[2])
    t["dehors"] = ~t.X_m.between(0, LONGUEUR) | ~t.Y_m.between(0, LARGEUR)
    x = t[~t.apparie]
    print("boîtes en trop par image : %.2f (dont hors terrain : %.2f)" % (len(x) / t.frame.nunique(), x.dehors.sum() / t.frame.nunique()))  # fmt: skip
    par_piste = t.groupby("track_id").agg(equipe=("equipe", "first"), n=("frame", "size"), en_trop=("apparie", lambda a: int((~a).sum())),
                                          dehors=("dehors", "mean"), X=("X_m", "median"), Y=("Y_m", "median"))  # fmt: skip
    par_piste["part_en_trop"] = (par_piste.en_trop / par_piste.n).round(2)
    print(par_piste[par_piste.part_en_trop > 0.3].sort_values("en_trop", ascending=False).round(1).to_string())
    print("pistes entièrement ou presque en trop :", int((par_piste.part_en_trop > 0.8).sum()), "/", len(par_piste))
