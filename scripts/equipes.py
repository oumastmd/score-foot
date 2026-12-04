"""Étape 3 (première partie) : équipes, gardiens et arbitres par la couleur des maillots.

Part des trajectoires produites par prototype_suivi.py (trajectoires.parquet) :
  1. pour chaque détection gardée, on découpe le haut du maillot et on retire la pelouse ;
  2. on résume chaque trajectoire par la couleur médiane de son maillot (espace Lab) ;
  3. K-means à 2 groupes sur les trajectoires : les deux équipes. Les trajectoires trop
     loin des deux couleurs sont « autres » : gardiens ou arbitres ;
  4. de chaque côté, l'« autre » le plus proche du but (dans le tiers de son camp) est le
     gardien de l'équipe qui défend ce but ; les autres sont des arbitres (ou des arbitres
     assistants s'ils longent une ligne de touche) ;
  5. contrôle par image : si la couleur d'une trajectoire change d'équipe en cours de
     route, c'est le signe d'un échange d'identifiant entre deux joueurs adverses.

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/equipes.py \
        --video data/raw/soccertrack_v2/videos/117093.mp4 \
        --dossier data/output/prototype_117093
"""
import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

LONGUEUR, LARGEUR = 105.0, 68.0


def kmeans(X, poids, k=2, essais=10, iterations=50, graine=0):
    """K-means pondéré (numpy seul). Renvoie les centres du meilleur essai."""
    rng = np.random.default_rng(graine)
    meilleur, inertie_min = None, np.inf
    for _ in range(essais):
        centres = X[rng.choice(len(X), k, replace=False, p=poids / poids.sum())]
        for _ in range(iterations):
            groupe = np.linalg.norm(X[:, None] - centres[None], axis=2).argmin(axis=1)
            nouveaux = np.array([np.average(X[groupe == j], axis=0, weights=poids[groupe == j])
                                 if (groupe == j).any() else centres[j] for j in range(k)])
            if np.allclose(nouveaux, centres):
                break
            centres = nouveaux
        inertie = (poids * np.linalg.norm(X - centres[groupe], axis=1) ** 2).sum()
        if inertie < inertie_min:
            meilleur, inertie_min = centres, inertie
    return meilleur

# Couleurs d'affichage (BGR).
COULEURS = {"A": (255, 160, 0), "B": (0, 0, 255), "arbitre": (0, 255, 255), "inconnu": (160, 160, 160)}


# ---------------------------------------------------------------- couleur d'un maillot
def couleur_maillot(img, x1, y1, x2, y2):
    """Couleur médiane (Lab) du haut du maillot, sans la pelouse. None si trop peu de pixels.

    On garde la bande entre 15 % et 50 % de la hauteur de la boîte (épaules et torse)
    et 25 % à 75 % de la largeur (on évite les bras et le fond sur les côtés).
    """
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + 0.15 * h), int(y1 + 0.50 * h)
    xa, xb = int(x1 + 0.25 * w), int(x1 + 0.75 * w)
    H, W = img.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    if yb - ya < 3 or xb - xa < 3:
        return None
    zone = img[ya:yb, xa:xb]
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(zone, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    pelouse = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 50)
    lab = lab[~pelouse]
    if len(lab) < 8:
        return None
    return np.median(lab, axis=0)


def extraire_couleurs(video, pred, pas):
    """Couleur du maillot de chaque détection, une image sur `pas`."""
    frames = sorted(pred.frame.unique())
    garder = set(frames[::pas])
    par_image = {f: p for f, p in pred.groupby("frame")}
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    lignes = []
    for f in range(frames[0], frames[-1] + 1):
        ok, img = cap.read()
        if not ok:
            break
        if f not in garder or f not in par_image:
            continue
        for r in par_image[f].itertuples():
            c = couleur_maillot(img, r.x1, r.y1, r.x2, r.y2)
            if c is not None:
                lignes.append((f, r.track_id, *c))
    cap.release()
    return pd.DataFrame(lignes, columns=["frame", "track_id", "L", "a", "b"])


# ---------------------------------------------------------------- classement
def espace(df, poids_L):
    """Coordonnées utilisées pour les distances de couleur.

    La luminosité L est réduite : un maillot blanc à l'ombre ou au soleil change
    beaucoup de luminosité mais peu de teinte (a, b). On la garde quand même en
    partie, car c'est elle qui sépare le noir de l'arbitre du blanc d'une équipe.
    """
    return np.c_[poids_L * df["L"].to_numpy(), df["a"].to_numpy(), df["b"].to_numpy()]


# Écart typique minimal pour L, a, b. La compression vidéo fait varier la teinte
# (a, b) de 3 à 5 unités : en dessous de 4, des maillots normaux sont rejetés.
ECART_MIN = np.array([8.0, 4.0, 4.0])


def ecarts_normalises(Lab, groupes, garde):
    """Distance de chaque trajectoire à chaque équipe, en nombre d'« écarts typiques ».

    Pour chaque équipe et chaque canal (L, a, b), on prend la médiane et un écart
    typique robuste (1,4826 × écart absolu médian). Une équipe dont le maillot varie
    beaucoup (le blanc, selon l'ombre et le soleil) tolère donc plus de variation
    qu'une équipe au maillot stable.
    """
    d = np.zeros((len(Lab), 2))
    stats = []
    for j in range(2):
        m = Lab[garde & (groupes == j)]
        centre = np.median(m, axis=0)
        ecart = np.maximum(1.4826 * np.median(np.abs(m - centre), axis=0), ECART_MIN)
        d[:, j] = np.linalg.norm((Lab - centre) / ecart, axis=1)
        stats.append((centre, ecart))
    return d, stats


def classer(couleurs, pred, seuil_autre, poids_L, seuil_ecarts):
    """Équipe A/B, gardien ou arbitre pour chaque trajectoire."""
    pistes = couleurs.groupby("track_id")[["L", "a", "b"]].median()
    pos = pred.groupby("track_id").agg(X=("X_m", "median"), Y=("Y_m", "median"),
                                        Y_min=("Y_m", "min"), Y_max=("Y_m", "max"),
                                        n=("frame", "size"))
    pistes = pistes.join(pos)

    # 1. Premier tri : K-means pondéré par la durée, avec un seuil fixe pour écarter
    #    les couleurs très différentes (gardiens, arbitre en noir).
    X = espace(pistes, poids_L)
    garde = np.ones(len(pistes), bool)
    poids = pistes.n.to_numpy().astype(float)
    for _ in range(3):
        centres = kmeans(X[garde], poids[garde])
        d = np.linalg.norm(X[:, None, :] - centres[None], axis=2)
        garde = d.min(axis=1) <= seuil_autre
    groupes = d.argmin(axis=1)

    # 2. Affinage : distance adaptée à la dispersion de chaque équipe.
    Lab = pistes[["L", "a", "b"]].to_numpy()
    for _ in range(3):
        d, stats = ecarts_normalises(Lab, groupes, garde)
        groupes, garde = d.argmin(axis=1), d.min(axis=1) <= seuil_ecarts
    pistes["groupe"] = groupes
    pistes["distance"] = d.min(axis=1)
    centres = np.array([espace(pd.DataFrame([s[0]], columns=["L", "a", "b"]), poids_L)[0] for s in stats])

    # L'équipe A est celle dont les joueurs sont en moyenne le plus à gauche :
    # elle défend le but de gauche (x = 0) sur cet extrait.
    ok = pistes[garde]
    x_moyen = ok.groupby("groupe").apply(lambda g: np.average(g.X, weights=g.n), include_groups=False)
    nom = {int(x_moyen.idxmin()): "A", int(x_moyen.idxmax()): "B"}
    pistes["equipe"] = pistes.groupe.map(nom)
    pistes["role"] = "joueur"

    # Gardiens : de chaque côté, le cas à part le plus proche du but, s'il reste dans le
    # tiers de son camp et hors des couloirs. Un gardien peut sortir de sa surface, mais il
    # reste le plus proche de son but. Les morceaux de même couleur que lui sont rattachés.
    autres = pistes[~garde]
    gardiens = {}
    for equipe, cote in [("A", 1), ("B", -1)]:
        candidats = autres[(autres.Y > 10) & (autres.Y < LARGEUR - 10)]
        candidats = candidats[(candidats.X < LONGUEUR / 3) if cote == 1 else (candidats.X > 2 * LONGUEUR / 3)]
        if len(candidats):
            g = candidats.X.idxmin() if cote == 1 else candidats.X.idxmax()
            couleur_g = pistes.loc[g, ["L", "a", "b"]].to_numpy(float)
            for tid, p in autres.iterrows():
                meme_couleur = np.linalg.norm(p[["L", "a", "b"]].to_numpy(float) - couleur_g) < 25
                meme_camp = (p.X < LONGUEUR / 2) if cote == 1 else (p.X > LONGUEUR / 2)
                if tid == g or (meme_couleur and meme_camp):
                    gardiens[tid] = equipe

    for tid, p in autres.iterrows():
        le_long_touche = p.Y_min > LARGEUR - 6 or p.Y_max < 6
        if tid in gardiens:
            pistes.loc[tid, ["role", "equipe"]] = ["gardien", gardiens[tid]]
        elif le_long_touche:
            pistes.loc[tid, ["role", "equipe"]] = ["arbitre_assistant", "arbitre"]
        else:
            pistes.loc[tid, ["role", "equipe"]] = ["arbitre", "arbitre"]
    pistes.attrs["centres"] = {nom[i]: centres[i].round(1).tolist() for i in nom}
    pistes.attrs["stats"] = {nom[i]: {"mediane_Lab": stats[i][0].round(1).tolist(),
                                      "ecart_typique_Lab": stats[i][1].round(1).tolist()} for i in nom}
    return pistes


def purete(couleurs, pistes, stats):
    """Part des images où la couleur du maillot correspond à l'équipe de la trajectoire.

    Seulement pour les joueurs de champ. Une pureté basse signale un échange
    d'identifiant avec un adversaire (ou des images où le joueur est masqué).
    """
    Lab = couleurs[["L", "a", "b"]].to_numpy()
    d = np.stack([np.linalg.norm((Lab - np.array(stats[e]["mediane_Lab"])) / np.array(stats[e]["ecart_typique_Lab"]), axis=1)
                  for e in ["A", "B"]], axis=1)
    couleurs = couleurs.assign(equipe_image=np.where(d.argmin(axis=1) == 0, "A", "B"))
    joueurs = pistes[pistes.role == "joueur"]
    c = couleurs[couleurs.track_id.isin(joueurs.index)]
    return c.groupby("track_id").apply(lambda g: float((g.equipe_image == joueurs.equipe[g.name]).mean()),
                                       include_groups=False)


# ---------------------------------------------------------------- sorties visuelles
def planche(video, pred, pistes, chemin, hauteur=110):
    """Une vignette par trajectoire (image du milieu), rangées par équipe et par rôle."""
    cap = cv2.VideoCapture(video)
    lignes = []
    for (equipe, role), groupe in pistes.sort_values("X").groupby(["equipe", "role"], sort=True):
        vignettes = []
        for tid, p in groupe.iterrows():
            q = pred[pred.track_id == tid]
            r = q.iloc[len(q) // 2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
            _, img = cap.read()
            m = 6
            crop = img[max(int(r.y1) - m, 0):int(r.y2) + m, max(int(r.x1) - m, 0):int(r.x2) + m]
            crop = cv2.resize(crop, (max(int(crop.shape[1] * hauteur / crop.shape[0]), 1), hauteur))
            crop = cv2.copyMakeBorder(crop, 0, 22, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
            cv2.putText(crop, str(tid), (3, hauteur + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            vignettes.append(crop)
        titre = np.full((hauteur + 22, 230, 3), 40, np.uint8)
        cv2.putText(titre, "%s / %s" % (equipe, role), (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COULEURS.get(equipe, (255, 255, 255)), 2)
        cv2.putText(titre, "%d trajectoires" % len(groupe), (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        lignes.append(np.hstack([titre] + vignettes))
    cap.release()
    largeur = max(l.shape[1] for l in lignes)
    lignes = [cv2.copyMakeBorder(l, 2, 2, 0, largeur - l.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20)) for l in lignes]
    cv2.imwrite(str(chemin), np.vstack(lignes))


def video_equipes(video, pred, pistes, chemin, apercu):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = sorted(pred.frame.unique())
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    sortie = imageio_ffmpeg.write_frames(
        str(chemin), (W, H), pix_fmt_in="bgr24", fps=fps, codec="libx264", quality=None, macro_block_size=8,
        ffmpeg_log_level="error", output_params=["-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"])
    sortie.send(None)
    par_image = {f: p for f, p in pred.groupby("frame")}
    for f in range(frames[0], frames[-1] + 1):
        ok, img = cap.read()
        if not ok:
            break
        p = par_image.get(f, pred.iloc[:0])
        compte = {"A": 0, "B": 0}
        for r in p.itertuples():
            info = pistes.loc[r.track_id]
            couleur = COULEURS.get(info.equipe, COULEURS["inconnu"])
            centre = (int((r.x1 + r.x2) / 2), int(r.y2))
            axes = (int((r.x2 - r.x1) * 0.7), int(0.35 * (r.x2 - r.x1) * 0.7))
            cv2.ellipse(img, centre, axes, 0, -45, 235, couleur, 2, cv2.LINE_AA)
            etiquette = {"gardien": "G", "arbitre": "ARB", "arbitre_assistant": "AA"}.get(info.role, str(r.track_id))
            cv2.putText(img, etiquette, (centre[0] - 10, centre[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur, 1, cv2.LINE_AA)
            if info.equipe in compte:
                compte[info.equipe] += 1
        cv2.putText(img, "t=%.1fs  equipe A (bleu): %d   equipe B (rouge): %d" % (f / fps, compte["A"], compte["B"]),
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        sortie.send(np.ascontiguousarray(img))
        if f == frames[len(frames) // 2]:
            cv2.imwrite(str(apercu), img)
    sortie.close()
    cap.release()


# ---------------------------------------------------------------- programme principal
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", required=True)
    a.add_argument("--dossier", required=True, help="dossier de sortie de prototype_suivi.py")
    a.add_argument("--pas", type=int, default=5, help="une image sur N pour mesurer les couleurs")
    a.add_argument("--seuil-autre", type=float, default=23.0,
                   help="premier tri : distance de couleur au-delà de laquelle une trajectoire n'appartient à aucune "
                        "des deux équipes. Sur le clip 117093, seules les valeurs de 22 à 24 classent tout juste")
    a.add_argument("--poids-luminosite", type=float, default=0.35,
                   help="poids de la luminosité L par rapport à la teinte (a, b) dans les distances")
    a.add_argument("--seuil-ecarts", type=float, default=3.2,
                   help="au-delà de ce nombre d'écarts typiques de son équipe, une trajectoire est gardien ou arbitre")
    a.add_argument("--sans-video", action="store_true")
    args = a.parse_args()
    dossier = Path(args.dossier)

    pred = pd.read_parquet(dossier / "trajectoires.parquet")
    pred = pred[pred.garde]
    couleurs = extraire_couleurs(args.video, pred, args.pas)
    pistes = classer(couleurs, pred, args.seuil_autre, args.poids_luminosite, args.seuil_ecarts)
    pistes["purete"] = purete(couleurs, pistes, pistes.attrs["stats"])
    pistes.drop(columns="groupe").reset_index().to_parquet(dossier / "equipes.parquet", index=False)

    planche(args.video, pred, pistes, dossier / "equipes_planche.jpg")
    if not args.sans_video:
        video_equipes(args.video, pred, pistes, dossier / "equipes.mp4", dossier / "equipes_apercu.jpg")

    # Joueurs présents en même temps : on compte par image, pour ne pas additionner des morceaux de trajectoire.
    roles = pred.merge(pistes[["equipe", "role"]], left_on="track_id", right_index=True)
    par_image = roles.groupby(["frame", "equipe", "role"]).size().unstack(["equipe", "role"], fill_value=0)
    resume = {
        "couleurs_equipes": pistes.attrs["stats"],
        "trajectoires": {"/".join(k): int(v) for k, v in pistes.groupby(["equipe", "role"]).size().items()},
        "presents_par_image_mediane": {"/".join(k): int(v) for k, v in par_image.median().items()},
        "purete_mediane": float(pistes.purete.median()),
        "trajectoires_purete_inf_80": pistes.index[pistes.purete < 0.8].tolist(),
    }
    json.dump(resume, open(dossier / "resume_equipes.json", "w"), indent=2, ensure_ascii=False)
    print(pistes.drop(columns=["groupe", "Y_min", "Y_max"]).round(2).sort_values(["equipe", "role", "X"]).to_string())
    print(json.dumps(resume, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
