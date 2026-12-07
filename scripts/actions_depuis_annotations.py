"""Fichier d'actions pour `scorefoot clips`, tiré des annotations officielles (source PROVISOIRE, sans ballon détecté).

Pour chaque action annotée d'un extrait, le joueur est la piste corrigée appariée, à cette image, au joueur annoté :
c'est ce que ferait le produit avec ses propres actions (le clip suit la piste, pas l'identité réelle).

    .venv/bin/python scripts/actions_depuis_annotations.py 117093 0 data/output/clips_117093/actions.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import critere_a as C  # noqa: E402

from scorefoot.actions.alignement import aligner  # noqa: E402


def main(sequence: str, debut_s: int, sortie: str) -> None:
    al, e, ids, _ = aligner(sequence, C.equipes_des_joueurs(sequence))
    t, _ = C.paires(sequence, debut_s)
    dans = e[(e.image_clip >= debut_s * C.FPS) & (e.image_clip < (debut_s + C.DUREE_S) * C.FPS)]
    lignes = []
    for r in dans.itertuples():
        g = ids.get(str(r.player_id)) if pd.notna(r.player_id) else None
        vu = t[(t.joueur == g) & (t.frame == r.image_clip)] if g is not None else t.iloc[:0]
        if len(vu):
            lignes.append({"joueur": int(vu.pred.iloc[0]), "image": int(r.image_clip), "type": r.label})
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    json.dump(lignes, open(sortie, "w"), indent=1)
    print("%d actions sur %d (joueur non vu à l'image : ignoré) → %s" % (len(lignes), len(dans), sortie))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
