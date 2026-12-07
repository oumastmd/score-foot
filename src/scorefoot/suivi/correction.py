"""Correction hors ligne du suivi grâce à la couleur des équipes.

1. Score de couleur sur chaque image : positif si la couleur ressemble à l'équipe A.
2. Découpe : quand le score lissé d'un joueur reste du côté adverse assez longtemps et
   assez nettement, sa trajectoire a changé de joueur (échange d'identifiant) : on coupe.
3. Recollage : la fin d'un morceau est reliée au début d'un morceau de la même équipe
   qui commence juste après, à une distance atteignable (algorithme hongrois).
4. Application : nouveaux identifiants, arbitres retirés, renumérotation 1, 2, 3...
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from scorefoot.config import Correction
from scorefoot.equipes.classement import distances_aux_equipes

INFINI = 1e9
ROLES_ARBITRES = ["arbitre", "arbitre_assistant", "hors_jeu"]  # retirés du suivi des joueurs


def scores_couleur(couleurs: pd.DataFrame, stats: dict, score_max: float) -> pd.DataFrame:
    """Score > 0 si la couleur ressemble à l'équipe A, < 0 si elle ressemble à B (borné à ±score_max)."""
    d = distances_aux_equipes(couleurs[["L", "a", "b"]].to_numpy(), stats)
    return couleurs.assign(score=np.clip(d["B"] - d["A"], -score_max, score_max))[["frame", "track_id", "score"]]


def point_de_bascule(s: np.ndarray, centre: int, demi_fenetre: int, signe: int) -> int:
    """Indice où couper autour de `centre` pour que le score brut change le mieux de signe.

    signe = +1 : on passe d'un score positif à négatif (la somme cumulée y est maximale) ;
    signe = -1 : l'inverse (la somme cumulée y est minimale).
    """
    a, b = max(centre - demi_fenetre, 1), min(centre + demi_fenetre, len(s) - 1)
    if a > b:
        return centre
    cumul = np.concatenate([[0], np.cumsum(s)])
    gain = [signe * (cumul[k] - cumul[0]) - signe * (cumul[-1] - cumul[k]) for k in range(a, b + 1)]
    return a + int(np.argmax(gain))


def decouper(pred: pd.DataFrame, scores: pd.DataFrame, pistes: pd.DataFrame, fps: float, r: Correction):
    """Coupe les trajectoires de joueurs aux échanges d'identifiant.

    Renvoie les détections avec une colonne `morceau` (track_id × 100 + numéro du
    morceau) et la liste des coupes.
    """
    fenetre = max(int(round(r.fenetre_s * fps)) | 1, 3)
    duree_min = int(round(r.duree_min_s * fps))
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
            if j - i + 1 >= duree_min and -lisse[i : j + 1].mean() >= r.marge_min:
                debut = point_de_bascule(s, i, fenetre, +1) if i > 0 else 0
                fin = point_de_bascule(s, j + 1, fenetre, -1) if j < len(s) - 1 else len(s)
                bornes += [debut, fin]
                coupes.append(
                    {
                        "track_id": int(tid),
                        "de_image": int(q.frame.iloc[min(debut, len(s) - 1)]),
                        "a_image": int(q.frame.iloc[fin - 1]),
                        "marge": round(float(-lisse[i : j + 1].mean()), 2),
                    }
                )
            i = j + 1
        bornes = sorted({b for b in bornes if 0 < b < len(s)})
        if bornes:
            numero = np.searchsorted(bornes, np.arange(len(s)), side="right")
            pred.loc[q.index, "morceau"] = tid * 100 + numero
    return pred, coupes


def resumer_morceaux(pred: pd.DataFrame, pistes: pd.DataFrame, n_bord: int) -> pd.DataFrame:
    """Équipe, rôle, début, fin et positions (médianes sur `n_bord` images) aux extrémités de chaque morceau."""
    lignes = []
    for m, q in pred.groupby("morceau"):
        q = q.sort_values("frame")
        tid = int(q.track_id.iloc[0])
        role, equipe = pistes.role[tid], pistes.equipe[tid]
        if role == "joueur":
            equipe = "A" if q.score.median() > 0 else "B"
        lignes.append(
            {
                "morceau": m,
                "track_id": tid,
                "role": role,
                "equipe": equipe,
                "debut": int(q.frame.iloc[0]),
                "fin": int(q.frame.iloc[-1]),
                "n": len(q),
                "X0": q.X_m.iloc[:n_bord].median(),
                "Y0": q.Y_m.iloc[:n_bord].median(),
                "X1": q.X_m.iloc[-n_bord:].median(),
                "Y1": q.Y_m.iloc[-n_bord:].median(),
            }
        )
    return pd.DataFrame(lignes).set_index("morceau")


def recoller(morceaux: pd.DataFrame, fps: float, r: Correction):
    """Relie chaque fin de morceau à au plus un début de morceau (même équipe, joueurs seulement).

    Un chevauchement de quelques images est accepté : aux points de bascule, les deux
    morceaux d'un échange se recouvrent légèrement. Renvoie (chaîne de chaque morceau,
    morceau suivant de chaque morceau).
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
            if (
                ecart < -r.chevauchement_max_images
                or ecart > r.ecart_max_s * fps
                or B.debut <= A.debut
                or B.fin <= A.fin
            ):
                continue
            distance = np.hypot(B.X0 - A.X1, B.Y0 - A.Y1)
            if distance <= r.tolerance_m + r.vitesse_max_m_s * max(ecart, 1) / fps:
                cout[a, b] = distance + r.cout_par_seconde * abs(ecart) / fps
    lignes, colonnes = linear_sum_assignment(cout)
    suivant = {ids[a]: ids[b] for a, b in zip(lignes, colonnes, strict=True) if cout[a, b] < INFINI}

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


def appliquer(pred: pd.DataFrame, morceaux: pd.DataFrame, chaine_de: dict, suivant: dict) -> pd.DataFrame:
    """Nouvel identifiant = premier morceau de la chaîne. Retire les arbitres et les images en double."""
    pred = pred.merge(morceaux[["role"]], left_on="morceau", right_index=True)
    pred = pred[~pred.role.isin(ROLES_ARBITRES)].copy()
    # Images en double : on coupe la fin d'un morceau là où commence le suivant.
    for a, b in suivant.items():
        pred = pred[~((pred.morceau == a) & (pred.frame >= morceaux.debut[b]))]
    pred["track_id"] = pred.morceau.map(chaine_de).astype(int)
    return pred.drop(columns=["role"])


def renumeroter(corrige: pd.DataFrame, morceaux: pd.DataFrame, chaine_de: dict):
    """Identifiants lisibles 1, 2, 3... par équipe puis par ordre d'apparition.

    Renvoie les trajectoires corrigées (avec equipe et role) et le tableau équipe/rôle par joueur.
    """
    equipe_finale = (
        morceaux.assign(chaine=morceaux.index.map(chaine_de))
        .groupby("chaine")
        .agg(equipe=("equipe", "first"), role=("role", "first"))
    )
    ordre = (
        corrige.merge(equipe_finale, left_on="track_id", right_index=True)
        .groupby("track_id")
        .agg(equipe=("equipe", "first"), debut=("frame", "min"))
        .sort_values(["equipe", "debut"])
    )
    numero = {ancien: i + 1 for i, ancien in enumerate(ordre.index)}
    corrige = corrige.assign(track_id=corrige.track_id.map(numero))
    equipe_finale = equipe_finale.loc[list(numero)].rename(index=numero)
    return corrige.merge(equipe_finale, left_on="track_id", right_index=True), equipe_finale
