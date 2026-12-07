"""Critère A de la version 1 : actions annotées retrouvées avec le bon joueur (seuil : 80 %).

Source d'actions PROVISOIRE : les actions annotées de SoccerTrack v2 (la détection du ballon n'existe pas encore).
Pour chaque action, le joueur annoté est relié à son identifiant de suivi (`scorefoot.actions.alignement`) ; l'action
est « retrouvée avec le bon joueur » si, à cette image, la piste corrigée appariée à ce joueur est bien la piste
principale de ce joueur sur l'extrait (affectation globale, comme l'IDR). Le clip de l'action sera donc celui du bon
joueur. Résultat limité par la qualité du lien joueur annoté ↔ piste, rapportée à part.

    .venv/bin/python scripts/critere_a.py
"""

import pandas as pd
from scipy.optimize import linear_sum_assignment

from scorefoot.actions.alignement import aligner
from scorefoot.config import RACINE
from scorefoot.evaluation.metriques import appariements
from scorefoot.io.soccertrack import charger_gt

GT = RACINE / "data/raw/soccertrack_v2/annotations/boxes.parquet"
SORTIES = RACINE / "data/output/validation_variantes/AVEC"
EXTRAITS = [("117093", 0), ("117093", 120), ("118575", 0), ("128057", 0), ("132877", 0),
            ("118576", 0), ("118576", 120), ("128058", 0), ("128058", 120)]  # fmt: skip
FPS, DUREE_S = 25, 30


def paires(sequence: str, debut_s: int):
    """Appariement image par image des joueurs annotés et des pistes corrigées : (table, pistes)."""
    pred = pd.read_parquet(SORTIES / f"{sequence}_t{debut_s}/trajectoires_corrigees.parquet")
    frames = list(range(debut_s * FPS, debut_s * FPS + DUREE_S * FPS))
    gt = charger_gt(GT, sequence, frames)
    gf, pf = dict(tuple(gt.groupby("frame"))), dict(tuple(pred.groupby("frame")))
    lignes = []
    for f in frames:
        g, p = gf.get(f), pf.get(f)
        if g is None or p is None:
            continue
        for i, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy()):
            lignes.append((f, int(g.track_id.iloc[i]), int(p.track_id.iloc[j]), p.equipe.iloc[j]))
    return pd.DataFrame(lignes, columns=["frame", "joueur", "pred", "equipe"]), pred


def equipes_des_joueurs(sequence: str) -> dict:
    t, _ = paires(sequence, 0)
    return {int(g): s.mode()[0] for g, s in t[t.equipe.isin(["A", "B"])].groupby("joueur").equipe}


def main():
    total = {"actions": 0, "bon": 0, "bon_large": 0, "sans_lien": 0}
    cache = {}
    for sequence, debut_s in EXTRAITS:
        if sequence not in cache:
            equipe = equipes_des_joueurs(sequence)
            al, e, ids, accord = aligner(sequence, equipe)
            cache[sequence] = (al, e, ids, accord)
        al, e, ids, accord = cache[sequence]
        t, _ = paires(sequence, debut_s)
        comptes = t.groupby(["joueur", "pred"]).size().unstack(fill_value=0)
        lignes, colonnes = linear_sum_assignment(-comptes.to_numpy())
        principal = {int(comptes.index[i]): int(comptes.columns[j]) for i, j in zip(lignes, colonnes, strict=True)}
        fenetre = e[(e.image_clip >= debut_s * FPS) & (e.image_clip < (debut_s + DUREE_S) * FPS)]
        bon = large = sans_lien = 0
        for r in fenetre.itertuples():
            g = ids.get(str(r.player_id)) if pd.notna(r.player_id) else None
            if g is None:
                sans_lien += 1
                continue
            vu = t[(t.joueur == g) & (t.frame == r.image_clip)]
            bon += int(len(vu) > 0 and vu.pred.iloc[0] == principal.get(g, -1))
            proche = t[(t.joueur == g) & (abs(t.frame - r.image_clip) <= 12)]
            large += int(len(proche) > 0 and (proche.pred == principal.get(g, -1)).mean() >= 0.5)
        n = len(fenetre)
        base = max(n - sans_lien, 1)
        print("%-8s %3d s : %3d actions, bon joueur %3d (%.0f %%), large (±0,5 s) %.0f %% | lien accord %.2f"
              % (sequence, debut_s, n, bon, 100 * bon / base, 100 * large / base, accord))
        total["actions"] += n - sans_lien
        total["bon"] += bon
        total["bon_large"] += large
        total["sans_lien"] += sans_lien
    print("TOTAL : %d actions, bon joueur %.1f %%, large %.1f %% (%d sans joueur annoté)" % (
        total["actions"], 100 * total["bon"] / total["actions"], 100 * total["bon_large"] / total["actions"],
        total["sans_lien"]))  # fmt: skip


if __name__ == "__main__":
    main()
