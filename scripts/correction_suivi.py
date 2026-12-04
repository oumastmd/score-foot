"""Étape 3 (deuxième partie) : corriger le suivi grâce à la couleur des équipes.

Part des sorties de prototype_suivi.py (trajectoires.parquet) et de equipes.py
(equipes.parquet, resume_equipes.json) :
  1. couleur du maillot sur chaque image, transformée en score : positif si elle
     ressemble à l'équipe de la trajectoire, négatif si elle ressemble à l'adversaire ;
  2. découpage : quand le score lissé reste négatif au moins `--duree-min` secondes avec
     une marge moyenne d'au moins `--marge-min`, la trajectoire a changé de joueur
     (échange d'identifiant avec un adversaire). On la coupe au point de bascule ;
  3. recollage : on relie la fin d'un morceau au début d'un autre morceau de la même
     équipe, s'il commence juste après et assez près pour qu'un joueur ait pu courir
     jusque-là (affectation optimale, algorithme hongrois) ;
  4. évaluation avant/après par rapport aux annotations, si elles sont fournies.

Les gardiens et les arbitres ne sont pas modifiés. Les arbitres sont retirés des
trajectoires corrigées.

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/correction_suivi.py \
        --video data/raw/soccertrack_v2/videos/117093.mp4 \
        --dossier data/output/prototype_117093 \
        --gt data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parent))
from equipes import extraire_couleurs, video_equipes  # noqa: E402

INFINI = 1e9


# ---------------------------------------------------------------- score de couleur
def scores_couleur(couleurs, stats):
    """Score > 0 si la couleur ressemble à l'équipe A, < 0 si elle ressemble à B (borné à ±5)."""
    Lab = couleurs[["L", "a", "b"]].to_numpy()
    d = {e: np.linalg.norm((Lab - np.array(stats[e]["mediane_Lab"])) / np.array(stats[e]["ecart_typique_Lab"]), axis=1)
         for e in ["A", "B"]}
    return couleurs.assign(score=np.clip(d["B"] - d["A"], -5, 5))[["frame", "track_id", "score"]]


# ---------------------------------------------------------------- découpage
def point_de_bascule(s, centre, demi_fenetre, signe):
    """Indice où couper autour de `centre` pour que le score brut change le mieux de signe.

    signe = +1 : on passe d'un score positif à négatif ; -1 : l'inverse.
    """
    a, b = max(centre - demi_fenetre, 1), min(centre + demi_fenetre, len(s) - 1)
    if a > b:
        return centre
    cumul = np.concatenate([[0], np.cumsum(s)])
    gain = [signe * (cumul[k] - cumul[0]) - signe * (cumul[-1] - cumul[k]) for k in range(a, b + 1)]
    return a + int(np.argmax(gain))


def decouper(pred, scores, pistes, fps, fenetre_s, duree_min_s, marge_min):
    """Coupe les trajectoires de joueurs aux échanges d'identifiant. Renvoie les détections avec `morceau`."""
    fenetre = max(int(round(fenetre_s * fps)) | 1, 3)
    duree_min = int(round(duree_min_s * fps))
    pred = pred.merge(scores, on=["frame", "track_id"], how="left")
    pred["morceau"] = pred.track_id * 100
    coupes = []
    for tid, q in pred[pred.track_id.isin(pistes.index[pistes.role == "joueur"])].groupby("track_id"):
        q = q.sort_values("frame")
        signe = 1 if pistes.equipe[tid] == "A" else -1
        s = (q.score.fillna(0) * signe).to_numpy()  # > 0 : couleur de sa propre équipe
        lisse = pd.Series(s).rolling(fenetre, center=True, min_periods=1).median().to_numpy()
        mauvais = lisse < 0
        bornes, i = [], 0
        while i < len(s):
            if not mauvais[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(s) and mauvais[j + 1]:
                j += 1
            if j - i + 1 >= duree_min and -lisse[i:j + 1].mean() >= marge_min:
                debut = point_de_bascule(s, i, fenetre, +1) if i > 0 else 0
                fin = point_de_bascule(s, j + 1, fenetre, -1) if j < len(s) - 1 else len(s)
                bornes += [debut, fin]
                coupes.append({"track_id": int(tid), "de_image": int(q.frame.iloc[min(debut, len(s) - 1)]),
                               "a_image": int(q.frame.iloc[fin - 1]), "marge": round(float(-lisse[i:j + 1].mean()), 2)})
            i = j + 1
        bornes = sorted({b for b in bornes if 0 < b < len(s)})
        if bornes:
            numero = np.searchsorted(bornes, np.arange(len(s)), side="right")
            pred.loc[q.index, "morceau"] = tid * 100 + numero
    return pred, coupes


# ---------------------------------------------------------------- recollage
def resumer_morceaux(pred, pistes, n_bord):
    """Équipe, rôle, début, fin et positions aux extrémités de chaque morceau."""
    lignes = []
    for m, q in pred.groupby("morceau"):
        q = q.sort_values("frame")
        tid = int(q.track_id.iloc[0])
        role, equipe = pistes.role[tid], pistes.equipe[tid]
        if role == "joueur":
            equipe = "A" if q.score.median() > 0 else "B"
        lignes.append({"morceau": m, "track_id": tid, "role": role, "equipe": equipe,
                       "debut": int(q.frame.iloc[0]), "fin": int(q.frame.iloc[-1]), "n": len(q),
                       "X0": q.X_m.iloc[:n_bord].median(), "Y0": q.Y_m.iloc[:n_bord].median(),
                       "X1": q.X_m.iloc[-n_bord:].median(), "Y1": q.Y_m.iloc[-n_bord:].median()})
    return pd.DataFrame(lignes).set_index("morceau")


def recoller(morceaux, fps, ecart_max_s, chevauchement_max, vitesse_max, tolerance_m):
    """Relie chaque fin de morceau à au plus un début de morceau (même équipe, joueurs seulement).

    Un chevauchement de quelques images est accepté : aux points de bascule, les deux
    morceaux d'un échange se recouvrent légèrement. Les images en double du morceau
    précédent seront retirées.
    """
    j = morceaux[morceaux.role == "joueur"]
    ids = j.index.to_numpy()
    cout = np.full((len(ids), len(ids)), INFINI)
    for a, ma in enumerate(ids):
        for b, mb in enumerate(ids):
            A, B = j.loc[ma], j.loc[mb]
            if ma == mb or A.equipe != B.equipe:
                continue
            ecart = B.debut - A.fin
            if ecart < -chevauchement_max or ecart > ecart_max_s * fps or B.debut <= A.debut or B.fin <= A.fin:
                continue
            distance = np.hypot(B.X0 - A.X1, B.Y0 - A.Y1)
            if distance <= tolerance_m + vitesse_max * max(ecart, 1) / fps:
                cout[a, b] = distance + 0.5 * abs(ecart) / fps
    lignes, colonnes = linear_sum_assignment(cout)
    suivant = {ids[a]: ids[b] for a, b in zip(lignes, colonnes) if cout[a, b] < INFINI}

    # Chaînes : on part des morceaux qui ne suivent aucun autre.
    precedents = set(suivant.values())
    chaine_de = {}
    for depart in morceaux.index:
        if depart in precedents:
            continue
        m, k = depart, depart
        while k is not None:
            chaine_de[k] = m
            k = suivant.get(k)
    return chaine_de, suivant


def appliquer(pred, morceaux, chaine_de, suivant):
    """Nouvel identifiant = premier morceau de la chaîne. Retire les arbitres et les images en double."""
    pred = pred.merge(morceaux[["role"]], left_on="morceau", right_index=True)
    pred = pred[~pred.role.isin(["arbitre", "arbitre_assistant"])].copy()
    # Images en double : on coupe la fin d'un morceau là où commence le suivant.
    for a, b in suivant.items():
        pred = pred[~((pred.morceau == a) & (pred.frame >= morceaux.debut[b]))]
    pred["track_id"] = pred.morceau.map(chaine_de).astype(int)
    return pred.drop(columns=["role"])


# ---------------------------------------------------------------- programme principal
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", required=True)
    a.add_argument("--dossier", required=True, help="dossier de sortie de prototype_suivi.py et equipes.py")
    a.add_argument("--fenetre", type=float, default=1.0, help="secondes de lissage du score de couleur")
    a.add_argument("--duree-min", type=float, default=1.0, help="secondes minimales d'une bascule de couleur")
    a.add_argument("--marge-min", type=float, default=3.5,
                   help="marge moyenne minimale (en écarts typiques) pour couper. Sur le clip 117093 : "
                        "4,4 à 4,8 pour les vrais échanges, 2,8 au plus pour les fausses alertes")
    a.add_argument("--ecart-max", type=float, default=3.0, help="secondes maximales entre deux morceaux recollés")
    a.add_argument("--chevauchement-max", type=int, default=15, help="images de recouvrement tolérées au recollage")
    a.add_argument("--vitesse-max", type=float, default=8.0, help="m/s, pour le recollage")
    a.add_argument("--tolerance", type=float, default=3.0, help="mètres, imprécision de position au recollage")
    a.add_argument("--gt")
    a.add_argument("--sequence")
    a.add_argument("--sans-video", action="store_true")
    args = a.parse_args()
    dossier = Path(args.dossier)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    tout = pd.read_parquet(dossier / "trajectoires.parquet")
    pred = tout[tout.garde].drop(columns="garde")
    pistes = pd.read_parquet(dossier / "equipes.parquet").set_index("track_id")
    stats = json.load(open(dossier / "resume_equipes.json"))["couleurs_equipes"]

    scores = scores_couleur(extraire_couleurs(args.video, pred, 1), stats)
    pred, coupes = decouper(pred, scores, pistes, fps, args.fenetre, args.duree_min, args.marge_min)
    morceaux = resumer_morceaux(pred, pistes, n_bord=int(fps // 5))
    chaine_de, suivant = recoller(morceaux, fps, args.ecart_max, args.chevauchement_max, args.vitesse_max, args.tolerance)
    corrige = appliquer(pred, morceaux, chaine_de, suivant)

    equipe_finale = morceaux.assign(chaine=morceaux.index.map(chaine_de)).groupby("chaine").agg(
        equipe=("equipe", "first"), role=("role", "first"))
    # Renumérotation lisible : 1, 2, 3... par équipe puis par ordre d'apparition.
    ordre = corrige.merge(equipe_finale, left_on="track_id", right_index=True).groupby("track_id").agg(
        equipe=("equipe", "first"), debut=("frame", "min")).sort_values(["equipe", "debut"])
    numero = {ancien: i + 1 for i, ancien in enumerate(ordre.index)}
    corrige["track_id"] = corrige.track_id.map(numero)
    equipe_finale = equipe_finale.loc[list(numero)].rename(index=numero)
    corrige = corrige.merge(equipe_finale, left_on="track_id", right_index=True)
    corrige.drop(columns=["morceau", "score"]).to_parquet(dossier / "trajectoires_corrigees.parquet", index=False)
    if not args.sans_video:
        video_equipes(args.video, corrige, equipe_finale, dossier / "suivi_corrige.mp4", dossier / "suivi_corrige_apercu.jpg")

    resume = {"coupes": coupes,
              "recollages": [{"de": int(morceaux.track_id[a]), "fin_image": int(morceaux.fin[a]),
                              "vers": int(morceaux.track_id[b]), "debut_image": int(morceaux.debut[b])}
                             for a, b in sorted(suivant.items(), key=lambda x: morceaux.fin[x[0]])],
              "trajectoires_avant": int(pred.track_id.nunique()),
              "trajectoires_apres": int(corrige.track_id.nunique())}

    if args.gt:
        from prototype_suivi import charger_gt, evaluer
        frames = sorted(tout.frame.unique())
        gt = charger_gt(args.gt, args.sequence, frames)
        sans_arbitres = pred[pred.track_id.isin(pistes.index[~pistes.role.isin(["arbitre", "arbitre_assistant"])])]
        decoupe_seule = sans_arbitres.assign(track_id=sans_arbitres.morceau)
        resume["evaluation"] = {
            "1_suivi_brut": evaluer(gt, pred, frames),
            "2_sans_arbitres": evaluer(gt, sans_arbitres, frames),
            "3_decoupe_seule": evaluer(gt, decoupe_seule, frames),
            "4_decoupe_et_recollage": evaluer(gt, corrige, frames),
        }
    json.dump(resume, open(dossier / "resume_correction.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(resume, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
