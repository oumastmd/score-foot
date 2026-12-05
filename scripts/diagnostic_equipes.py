"""Diagnostic du classement par équipe (phase 4.1) : comparaison avec les joueurs annotés.

Les annotations de SoccerTrack v2 ne donnent pas l'équipe, mais l'identité de chacun des
22 joueurs. On apparie nos trajectoires aux joueurs annotés (IoU ≥ 0,5, image par image)
et on regarde, pour chaque joueur, à quelle classe (A, B, gardien, arbitre) il a été donné.
Un vrai joueur classé « arbitre » ou partagé entre A et B est une erreur de classement.

    .venv/bin/python scripts/diagnostic_equipes.py data/output/validation/128057_t0 128057
"""

import sys

import pandas as pd

from scorefoot.evaluation.metriques import appariements
from scorefoot.io.soccertrack import charger_gt

GT = "data/raw/soccertrack_v2/annotations/boxes.parquet"


def par_joueur(dossier: str, sequence: str) -> pd.DataFrame:
    """Pour chaque joueur annoté : part de ses images attribuées à chaque classe."""
    pred = pd.read_parquet(f"{dossier}/trajectoires.parquet")
    eq = pd.read_parquet(f"{dossier}/equipes.parquet").set_index("track_id")
    gt = charger_gt(GT, sequence, sorted(pred.frame.unique()))
    gt_f = dict(tuple(gt.groupby("frame")))
    lignes = []
    for f, p in pred.groupby("frame"):
        if f not in gt_f:
            continue
        g = gt_f[f]
        for i, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy()):
            t = int(p.track_id.iloc[j])
            lignes.append((int(g.track_id.iloc[i]), "%s/%s" % (eq.equipe.get(t, "?"), eq.role.get(t, "?"))))
    m = pd.DataFrame(lignes, columns=["joueur_annote", "classe"])
    return pd.crosstab(m.joueur_annote, m.classe, normalize="index").round(2)


def resume(t: pd.DataFrame) -> dict:
    arbitre = t[[c for c in t.columns if c.startswith("arbitre")]].sum(axis=1)
    equipes = t.reindex(columns=["A/joueur", "B/joueur"], fill_value=0)
    return {
        "joueurs_classes_arbitres": int((arbitre > 0.5).sum()),
        "part_images_arbitre": round(float(arbitre.mean()), 3),
        "joueurs_partages_A_B": int((equipes.min(axis=1) > 0.15).sum()),
    }


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t = par_joueur(sys.argv[1], sys.argv[2])
    print(t.to_string())
    print(resume(t))
