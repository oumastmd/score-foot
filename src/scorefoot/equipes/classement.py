"""Classement des trajectoires : équipe A, équipe B, gardiens, arbitres, arbitres assistants.

1. Premier tri : K-means à 2 groupes sur la couleur médiane des trajectoires, pondéré
   par leur durée, avec un seuil fixe qui écarte les couleurs très différentes.
2. Affinage : distance de chaque trajectoire à chaque équipe en « écarts typiques »,
   pour que chaque équipe tolère sa propre variation (le blanc varie beaucoup).
3. Cas à part (loin des deux équipes) : de chaque côté, le plus proche du but est le
   gardien ; ceux qui longent une touche sont des arbitres assistants ; l'arbitre central
   est le plus éloigné des deux équipes, avec les morceaux de même couleur qui ne se
   chevauchent pas dans le temps (un seul arbitre central à la fois). Tous les autres
   cas à part sont des joueurs au soleil ou à l'ombre : ils vont à l'équipe la plus proche.
4. Hors jeu : une trajectoire longue qui ne sort jamais d'une petite zone collée à une ligne de
   touche ou de but (remplaçant, staff, ramasseur de balle), même de la couleur d'une équipe, n'est
   pas un joueur : rôle « hors_jeu », retirée comme les arbitres.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scorefoot.config import Config


def kmeans(
    X: np.ndarray, poids: np.ndarray, k: int = 2, essais: int = 10, iterations: int = 50, graine: int = 0
) -> np.ndarray:
    """K-means pondéré (numpy seul). Renvoie les centres du meilleur essai (inertie minimale)."""
    rng = np.random.default_rng(graine)
    meilleur, inertie_min = None, np.inf
    for _ in range(essais):
        centres = X[rng.choice(len(X), k, replace=False, p=poids / poids.sum())]
        for _ in range(iterations):
            groupe = np.linalg.norm(X[:, None] - centres[None], axis=2).argmin(axis=1)
            nouveaux = np.array(
                [
                    np.average(X[groupe == j], axis=0, weights=poids[groupe == j])
                    if (groupe == j).any()
                    else centres[j]
                    for j in range(k)
                ]
            )
            if np.allclose(nouveaux, centres):
                break
            centres = nouveaux
        inertie = (poids * np.linalg.norm(X - centres[groupe], axis=1) ** 2).sum()
        if inertie < inertie_min:
            meilleur, inertie_min = centres, inertie
    return meilleur


def espace(df: pd.DataFrame, poids_L: float) -> np.ndarray:
    """Coordonnées des distances de couleur : luminosité réduite, teinte (a, b) entière.

    Un maillot blanc à l'ombre ou au soleil change beaucoup de luminosité mais peu de
    teinte. On garde quand même L en partie : c'est elle qui sépare le noir de l'arbitre
    du blanc d'une équipe.
    """
    return np.c_[poids_L * df["L"].to_numpy(), df["a"].to_numpy(), df["b"].to_numpy()]


def ecarts_normalises(Lab: np.ndarray, groupes: np.ndarray, garde: np.ndarray, ecart_min: np.ndarray):
    """Distance de chaque trajectoire à chaque équipe, en nombre d'« écarts typiques ».

    Pour chaque équipe et chaque canal (L, a, b) : médiane et écart typique robuste
    (1,4826 × écart absolu médian), jamais inférieur à `ecart_min`.
    Renvoie la matrice des distances (n, 2) et, par équipe, (médiane, écart typique).
    """
    d = np.zeros((len(Lab), 2))
    stats = []
    for j in range(2):
        m = Lab[garde & (groupes == j)]
        centre = np.median(m, axis=0)
        ecart = np.maximum(1.4826 * np.median(np.abs(m - centre), axis=0), ecart_min)
        d[:, j] = np.linalg.norm((Lab - centre) / ecart, axis=1)
        stats.append((centre, ecart))
    return d, stats


def arbitre_central(candidats: pd.DataFrame, r, couleur_assistants: np.ndarray | None = None) -> set:
    """Trajectoires de l'arbitre central parmi les cas à part restés sur le terrain.

    Il n'y a qu'un arbitre central, habillé comme ses assistants : si l'on connaît leur couleur, on part
    du cas le plus proche d'elle (à moins de `arbitre_couleur_assistants`), sinon du cas le plus éloigné
    des deux équipes. Puis on ajoute, du plus éloigné au plus proche, les morceaux de même couleur qui ne chevauchent
    pas dans le temps ceux déjà retenus (au plus `arbitre_chevauchement_max_images` images).
    `candidats` : colonnes L, a, b, distance, debut, fin.
    """
    if candidats.empty:
        return set()
    ordre = candidats.sort_values("distance", ascending=False)
    graine = ordre.index[0]
    if couleur_assistants is not None:
        ecart = np.linalg.norm(candidats[["L", "a", "b"]].to_numpy(float) - couleur_assistants, axis=1)
        if ecart.min() < r.arbitre_couleur_assistants:
            graine = candidats.index[ecart.argmin()]
    couleur = candidats.loc[graine, ["L", "a", "b"]].to_numpy(float)
    retenus = [graine]
    for tid, p in ordre.drop(index=graine).iterrows():
        if np.linalg.norm(p[["L", "a", "b"]].to_numpy(float) - couleur) >= r.arbitre_meme_couleur:
            continue
        chevauche = any(
            min(p.fin, candidats.fin[t]) - max(p.debut, candidats.debut[t]) > r.arbitre_chevauchement_max_images
            for t in retenus
        )
        if not chevauche:
            retenus.append(tid)
    return set(retenus)


ECARTS_COULEUR = ["trajectoires", "images", "luminosite_images"]


def stats_par_image(
    couleurs: pd.DataFrame, pistes: pd.DataFrame, stats: dict, ecart_min: np.ndarray, mode: str
) -> dict:
    """Couleur de chaque équipe pour les scores image par image (pureté, correction).

    Le score d'une image compare sa couleur à chaque équipe en écarts typiques. Trois façons
    de mesurer l'écart typique (phase 4.3, choix par validation sur des extraits jamais vus) :
    - "trajectoires" : sur les médianes des trajectoires de l'équipe (méthode d'origine) ;
      une ombre peut alors faire basculer un joueur dans l'autre équipe ;
    - "images" : sur toutes les images des joueurs de l'équipe (soleil, ombre et postures) ;
    - "luminosite_images" : sur toutes les images pour la luminosité L, que l'ombre change,
      et sur les trajectoires pour la teinte (a, b), que l'ombre change peu.
    """
    if mode not in ECARTS_COULEUR:
        raise ValueError("equipes.ecart_couleur inconnu : %r (choix : %s)" % (mode, ", ".join(ECARTS_COULEUR)))
    joueurs = pistes[pistes.role == "joueur"]
    resultat = {}
    for e, (centre, ecart) in stats.items():
        images = couleurs[couleurs.track_id.isin(joueurs.index[joueurs.equipe == e])][["L", "a", "b"]].to_numpy()
        if mode == "images" and len(images):
            centre = np.median(images, axis=0)
            ecart = np.maximum(1.4826 * np.median(np.abs(images - centre), axis=0), ecart_min)
        elif mode == "luminosite_images" and len(images):
            ecart = ecart.copy()
            ecart[0] = max(1.4826 * np.median(np.abs(images[:, 0] - np.median(images[:, 0]))), ecart[0])
        resultat[e] = {"mediane_Lab": np.round(centre, 1).tolist(), "ecart_typique_Lab": np.round(ecart, 1).tolist()}
    return resultat


def hors_jeu_immobiles(joueurs: pd.DataFrame, longueur: float, largeur: float, r) -> list:
    """Trajectoires longues, immobiles (zone de moins de `hors_jeu_etendue_m`) et collées à une ligne ou au-delà.

    Un joueur qui lance une touche reste quelques secondes sur la ligne : la durée minimale
    (`hors_jeu_duree_min_images`) est bien plus longue.
    """
    marge = r.hors_jeu_marge_ligne_m
    sur_ligne = (
        (joueurs.Y < marge) | (joueurs.Y > largeur - marge) | (joueurs.X < marge) | (joueurs.X > longueur - marge)
    )
    immobile = (joueurs.etendue_X <= r.hors_jeu_etendue_m) & (joueurs.etendue_Y <= r.hors_jeu_etendue_m)
    return list(joueurs.index[sur_ligne & immobile & (joueurs.n >= r.hors_jeu_duree_min_images)])


def classer(couleurs: pd.DataFrame, pred: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Équipe (A, B, arbitre) et rôle (joueur, gardien, arbitre, arbitre_assistant, hors_jeu) de chaque trajectoire.

    `couleurs` : frame, track_id, L, a, b ; `pred` : trajectoires avec X_m, Y_m.
    Renvoie un tableau indexé par track_id. `attrs["stats"]` : couleur de chaque équipe.
    """
    r, t = cfg.equipes, cfg.terrain
    longueur, largeur = t.longueur_m, t.largeur_m
    pistes = couleurs.groupby("track_id")[["L", "a", "b"]].median()
    pos = pred.groupby("track_id").agg(
        X=("X_m", "median"), Y=("Y_m", "median"), Y_min=("Y_m", "min"), Y_max=("Y_m", "max"), n=("frame", "size"),
        debut=("frame", "min"), fin=("frame", "max"),
    )  # fmt: skip
    etendue = pred.groupby("track_id").agg(
        etendue_X=("X_m", lambda v: v.quantile(0.95) - v.quantile(0.05)),
        etendue_Y=("Y_m", lambda v: v.quantile(0.95) - v.quantile(0.05)),
    )
    pistes = pistes.join(pos).join(etendue)

    # 1. Premier tri.
    X = espace(pistes, r.poids_luminosite)
    garde = np.ones(len(pistes), bool)
    poids = pistes.n.to_numpy().astype(float)
    for _ in range(3):
        centres = kmeans(
            X[garde], poids[garde], essais=r.kmeans_essais, iterations=r.kmeans_iterations, graine=r.kmeans_graine
        )
        d = np.linalg.norm(X[:, None, :] - centres[None], axis=2)
        garde = d.min(axis=1) <= r.seuil_autre
    groupes = d.argmin(axis=1)

    # 2. Affinage.
    Lab = pistes[["L", "a", "b"]].to_numpy()
    ecart_min = np.array([r.ecart_min_L, r.ecart_min_a, r.ecart_min_b])
    for _ in range(3):
        d, stats = ecarts_normalises(Lab, groupes, garde, ecart_min)
        groupes, garde = d.argmin(axis=1), d.min(axis=1) <= r.seuil_ecarts
    pistes["groupe"] = groupes
    pistes["distance"] = d.min(axis=1)

    # L'équipe A est celle dont les joueurs sont en moyenne le plus à gauche.
    ok = pistes[garde]
    x_moyen = ok.groupby("groupe").apply(lambda g: np.average(g.X, weights=g.n), include_groups=False)
    nom = {int(x_moyen.idxmin()): "A", int(x_moyen.idxmax()): "B"}
    pistes["equipe"] = pistes.groupe.map(nom)
    pistes["role"] = "joueur"

    # 3. Gardiens, arbitres assistants, arbitre central ; les autres cas à part rejoignent une équipe.
    autres = pistes[~garde]
    sur_terrain = (autres.Y >= 0) & (autres.Y <= largeur) & (autres.X >= 0) & (autres.X <= longueur)
    gardiens = {}
    for equipe, cote in [("A", 1), ("B", -1)]:
        candidats = autres[(autres.Y > r.gardien_couloir_m) & (autres.Y < largeur - r.gardien_couloir_m)]
        candidats = candidats[(candidats.X < longueur / 3) if cote == 1 else (candidats.X > 2 * longueur / 3)]
        if len(candidats):
            g = candidats.X.idxmin() if cote == 1 else candidats.X.idxmax()
            couleur_g = pistes.loc[g, ["L", "a", "b"]].to_numpy(float)
            for tid, p in autres[sur_terrain].iterrows():
                meme_couleur = np.linalg.norm(p[["L", "a", "b"]].to_numpy(float) - couleur_g) < r.gardien_meme_couleur
                meme_camp = (p.X < longueur / 2) if cote == 1 else (p.X > longueur / 2)
                if tid == g or (meme_couleur and meme_camp):
                    gardiens[tid] = equipe

    assistants = {
        tid for tid, p in autres.iterrows()
        if tid not in gardiens and (p.Y_min > largeur - r.assistant_couloir_m or p.Y_max < r.assistant_couloir_m)
    }  # fmt: skip
    couleur_assistants = None
    if assistants:
        couleur_assistants = pistes.loc[sorted(assistants), ["L", "a", "b"]].median().to_numpy(float)
    arbitres = arbitre_central(autres.drop(index=[*gardiens, *assistants]), r, couleur_assistants)

    for tid in autres.index:
        if tid in gardiens:
            pistes.loc[tid, ["role", "equipe"]] = ["gardien", gardiens[tid]]
        elif tid in assistants:
            pistes.loc[tid, ["role", "equipe"]] = ["arbitre_assistant", "arbitre"]
        elif tid in arbitres:
            pistes.loc[tid, ["role", "equipe"]] = ["arbitre", "arbitre"]
        else:  # joueur au soleil ou à l'ombre : équipe la plus proche
            pistes.loc[tid, ["role", "equipe"]] = ["joueur", nom[int(pistes.groupe[tid])]]
    hors_jeu = hors_jeu_immobiles(pistes[pistes.role == "joueur"], longueur, largeur, r)
    pistes.loc[hors_jeu, ["role", "equipe"]] = ["hors_jeu", "hors_jeu"]
    par_equipe = {nom[i]: stats[i] for i in nom}
    pistes.attrs["stats"] = stats_par_image(couleurs, pistes, par_equipe, ecart_min, r.ecart_couleur)
    return pistes


def distances_aux_equipes(Lab: np.ndarray, stats: dict) -> dict[str, np.ndarray]:
    """Distance (en écarts typiques) de chaque couleur à chaque équipe, à partir de `stats`."""
    return {
        e: np.linalg.norm((Lab - np.array(stats[e]["mediane_Lab"])) / np.array(stats[e]["ecart_typique_Lab"]), axis=1)
        for e in ["A", "B"]
    }


def purete(couleurs: pd.DataFrame, pistes: pd.DataFrame, stats: dict) -> pd.Series:
    """Part des images où la couleur du maillot correspond à l'équipe de la trajectoire (joueurs de champ).

    Une pureté basse signale un échange d'identifiant avec un adversaire, ou des images
    où le joueur est masqué.
    """
    d = distances_aux_equipes(couleurs[["L", "a", "b"]].to_numpy(), stats)
    couleurs = couleurs.assign(equipe_image=np.where(np.stack([d["A"], d["B"]], axis=1).argmin(axis=1) == 0, "A", "B"))
    joueurs = pistes[pistes.role == "joueur"]
    c = couleurs[couleurs.track_id.isin(joueurs.index)]
    return c.groupby("track_id").apply(
        lambda g: float((g.equipe_image == joueurs.equipe[g.name]).mean()), include_groups=False
    )
