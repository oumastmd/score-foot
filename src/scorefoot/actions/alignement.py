"""Actions annotées de SoccerTrack v2 (`bas/`) alignées sur nos clips de 4 minutes.

Les actions sont numérotées dans la vidéo d'une mi-temps ; nos clips en sont un extrait de 4 minutes dont la
position n'est pas documentée. On la retrouve avec le ballon (`ball/`, en mètres, centré sur le terrain) : à
chaque action, il est au pied du joueur concerné. On cherche le décalage où, à chaque action, un joueur des
annotations de suivi (`mot/`) se trouve au plus près du ballon ; l'écart médian doit être de l'ordre de 2 m.

Constaté sur les 6 matchs (7 déc. 2026) : aucun retournement d'axe nécessaire, et le bon décalage est net
(écart médian de 1,7 à 2,5 m contre au moins 3,3 m pour le suivant).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from scorefoot.config import RACINE
from scorefoot.geometrie.calibration import Calibration

OFF = RACINE / "data/raw/soccertrack_v2_officiel"
LONGUEUR_M, LARGEUR_M = 105.0, 68.0
ACTIONS_MIN = 20  # sous ce nombre d'actions dans la fenêtre, le décalage n'est pas évalué


@dataclass(frozen=True)
class Alignement:
    mi_temps: int
    decalage: int  # image de la mi-temps où commence le clip
    ecart_m: float  # écart médian ballon ↔ joueur le plus proche, aux actions
    ecart_suivant_m: float  # meilleur écart d'un autre candidat : mesure la netteté
    n_actions: int


def chercher_decalage(P: np.ndarray, images: np.ndarray, ballon: np.ndarray):
    """Meilleur décalage pour une mi-temps : (écart médian, décalage, nombre d'actions), ou None.

    `P` : positions des joueurs du clip en mètres, (images, joueurs, 2), NaN si absent ;
    `images` : images des actions dans la mi-temps (triées) ; `ballon` : (len(images), 2) en mètres.
    """
    n = len(P)
    meilleur = None
    for o in range(0, int(images.max()) - n + 2):
        lo, hi = np.searchsorted(images, [o, o + n])
        if hi - lo < ACTIONS_MIN:
            continue
        d = np.linalg.norm(P[images[lo:hi] - o] - ballon[lo:hi, None, :], axis=2)
        score = float(np.median(np.nanmin(d, axis=1)))
        if meilleur is None or score < meilleur[0]:
            meilleur = (score, o, int(hi - lo))
    return meilleur


def ecarts_par_decalage(P: np.ndarray, images: np.ndarray, ballon: np.ndarray) -> dict[int, float]:
    """Écart médian de chaque décalage évaluable (sert à mesurer la netteté du meilleur)."""
    n, sortie = len(P), {}
    for o in range(0, int(images.max()) - n + 2):
        lo, hi = np.searchsorted(images, [o, o + n])
        if hi - lo >= ACTIONS_MIN:
            d = np.linalg.norm(P[images[lo:hi] - o] - ballon[lo:hi, None, :], axis=2)
            sortie[o] = float(np.median(np.nanmin(d, axis=1)))
    return sortie


def identifiants_joueurs(
    P: np.ndarray,
    images_clip: np.ndarray,
    ballon: np.ndarray,
    joueur: np.ndarray,
    cote: np.ndarray | None = None,
    equipe_piste: np.ndarray | None = None,
):
    """Quel identifiant de suivi est quel joueur annoté ? Vote, puis affectation un-pour-un.

    À chaque action, le joueur le plus proche du ballon vote pour l'annoté. Si l'on connaît le côté de chaque
    action (`cote` : « left » ou « right ») et l'équipe de chaque piste (`equipe_piste` : « A », « B » ou None),
    on n'autorise que les affectations de même équipe, dans l'orientation (left = A ou left = B) qui rassemble
    le plus de votes.

    Renvoie ({joueur annoté: indice de colonne de P}, part des actions où le plus proche est bien la piste retenue).
    """
    d = np.linalg.norm(P[images_clip] - ballon[:, None, :], axis=2)
    d = np.where(np.isnan(d), np.inf, d)
    plus_proche = d.argmin(axis=1)
    noms = np.unique(joueur)
    votes = np.array([np.bincount(plus_proche[joueur == j], minlength=P.shape[1]) for j in noms], float)
    meilleur = None
    orientations = [None] if cote is None or equipe_piste is None else [("left", "A"), ("left", "B")]
    for orientation in orientations:
        cout = -votes.copy()
        if orientation is not None:
            for i, j in enumerate(noms):
                cote_j = pd.Series(cote[joueur == j]).mode()[0]
                for c in range(P.shape[1]):
                    attendu = orientation[1] if cote_j == "left" else {"A": "B", "B": "A"}[orientation[1]]
                    if equipe_piste[c] not in (None, attendu):
                        cout[i, c] += 1e6
        lignes, colonnes = linear_sum_assignment(cout)
        total = votes[lignes, colonnes].sum()
        if meilleur is None or total > meilleur[0]:
            meilleur = (total, lignes, colonnes)
    _, lignes, colonnes = meilleur
    table = {noms[i]: int(votes[i].argmax()) for i in range(len(noms))}  # repli : vote simple
    table.update({noms[i]: int(c) for i, c in zip(lignes, colonnes, strict=True)})
    accord = np.mean([plus_proche[i] == table[j] for i, j in enumerate(joueur)])
    return table, float(accord)


def positions_clip(sequence: str):
    """(identifiants de suivi, positions (images, joueurs, 2) en mètres) d'après `mot/` et les points clés."""
    mot = pd.read_csv(OFF / f"mot/{sequence}.txt", header=None, usecols=range(6), names=["f", "id", "x", "y", "w", "h"])
    calib = Calibration.depuis_points_cles(OFF / f"raw/{sequence}/{sequence}_keypoints.json")
    xy = calib.vers_metres(np.c_[mot.x + mot.w / 2, mot.y + mot.h])
    ids = sorted(mot.id.unique())
    P = np.full((int(mot.f.max()) + 1, len(ids), 2), np.nan)
    P[mot.f.to_numpy(), np.searchsorted(ids, mot.id.to_numpy())] = xy
    return ids, P


def actions_annotees(sequence: str) -> pd.DataFrame:
    a = pd.DataFrame(json.load(open(OFF / f"bas/{sequence}/{sequence}_12_class_events.json"))["actions"])
    a["mi_temps"] = a.gameTime.str.split(" - ").str[0].astype(int)
    return a.sort_values(["mi_temps", "frame"]).reset_index(drop=True)


def ballon_aux_images(sequence: str, mi_temps: int, images: np.ndarray) -> np.ndarray:
    """Position du ballon (mètres, origine au coin du terrain) aux images de la mi-temps."""
    b = np.load(OFF / f"ball/{sequence}_{'1st' if mi_temps == 1 else '2nd'}_ball.npz")
    i = np.clip(images, 0, len(b["x"]) - 1)
    return np.c_[LONGUEUR_M / 2 + b["x"][i], LARGEUR_M / 2 + b["y"][i]]


def aligner(sequence: str, equipe_des_pistes: dict | None = None):
    """Aligne les actions de `sequence` sur son clip. Renvoie (Alignement, actions du clip, identifiants, accord).

    `equipe_des_pistes` : équipe (A ou B) de chaque identifiant de `mot/`, si on la connaît.
    Les actions du clip ont une colonne `image_clip` ; `identifiants` associe chaque `player_id` annoté à
    l'identifiant de suivi (colonne `id` de `mot/`) ; `accord` est la part des actions confirmées par ce vote.
    """
    ids, P = positions_clip(sequence)
    a = actions_annotees(sequence)
    candidats = []
    for mi, e in a.groupby("mi_temps"):
        images = e.frame.to_numpy()
        ballon = ballon_aux_images(sequence, mi, images)
        ecarts = ecarts_par_decalage(P, images, ballon)
        if not ecarts:
            continue
        o = min(ecarts, key=ecarts.get)
        autres = [v for k, v in ecarts.items() if abs(k - o) > len(P)]  # hors du voisinage immédiat du meilleur
        candidats.append((ecarts[o], int(mi), o, min(autres) if autres else float("inf")))
    ecart, mi, o, suivant = min(candidats)
    e = a[(a.mi_temps == mi) & (a.frame >= o) & (a.frame < o + len(P))].assign(image_clip=lambda x: x.frame - o)
    ballon = ballon_aux_images(sequence, mi, e.frame.to_numpy())
    connu = e.player_id.notna().to_numpy()  # certaines actions n'ont pas de joueur annoté
    equipe_piste = None if equipe_des_pistes is None else np.array([equipe_des_pistes.get(int(i)) for i in ids], object)
    table, accord = identifiants_joueurs(
        P, e.image_clip.to_numpy()[connu], ballon[connu], e.player_id.to_numpy()[connu].astype(str),
        e.team.to_numpy()[connu], equipe_piste,
    )  # fmt: skip
    autre_mi = [c[0] for c in candidats if c[1] != mi]
    suivant = min(suivant, *autre_mi) if autre_mi else suivant
    al = Alignement(mi, o, ecart, suivant, len(e))
    return al, e, {j: int(ids[c]) for j, c in table.items()}, accord
