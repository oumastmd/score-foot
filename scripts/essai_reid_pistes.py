# ruff: noqa: E501
"""Essai Re-ID sur les VRAIES pistes (phase 4.7b) : coupe par apparence puis recollage avec coût d'apparence.

Comparé à la correction actuelle (couleur + mouvement) sur un extrait déjà suivi, avec les mêmes mesures
(`evaluer`). Rien n'est modifié dans le paquet : les variantes sont codées ici.

    .venv/bin/python scripts/essai_reid_pistes.py data/output/validation_variantes/AVEC/128058_t120 128058 3000
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from essai_reid import H, W, modele, vers_tenseur  # noqa: E402

from scorefoot.config import RACINE, charger_config  # noqa: E402
from scorefoot.equipes.couleur import extraire_couleurs  # noqa: E402
from scorefoot.evaluation.metriques import evaluer  # noqa: E402
from scorefoot.io.soccertrack import charger_gt  # noqa: E402
from scorefoot.schemas import lire_table  # noqa: E402
from scorefoot.suivi.correction import (  # noqa: E402
    INFINI,
    appliquer,
    decouper,
    recoller,
    renumeroter,
    resumer_morceaux,
    scores_couleur,
)

GT = RACINE / "data/raw/soccertrack_v2/annotations/boxes.parquet"
POIDS = RACINE / "data/output/reid_essai/modele_strict.pt"
PAS = 5  # une image sur 5 pour l'apparence


def embeddings(video: str, pred: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Une ligne par boîte de pred aux images multiples de PAS : frame, track_id, vecteur normalisé."""
    if cache.exists():
        return pd.read_pickle(cache)
    sel = pred[pred.frame % PAS == 0]
    par_image = dict(tuple(sel.groupby("frame")))
    cap = cv2.VideoCapture(video)
    crops, cles = [], []
    for f in range(int(sel.frame.max()) + 1):
        if f not in par_image:
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok:
            continue
        for r in par_image[f].itertuples():
            x1, y1, x2, y2 = (int(round(v)) for v in (r.x1, r.y1, r.x2, r.y2))
            c = img[max(y1, 0) : y2, max(x1, 0) : x2]
            if c.shape[0] < 12 or c.shape[1] < 6:
                continue
            crops.append(cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))
            cles.append((f, int(r.track_id)))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = modele(66).to(dev)
    m.load_state_dict(torch.load(POIDS, map_location=dev))
    m.eval()
    X = np.stack(crops)
    with torch.no_grad():
        E = np.concatenate([m(vers_tenseur(X[i : i + 256], dev)).cpu().numpy() for i in range(0, len(X), 256)])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    out = pd.DataFrame(cles, columns=["frame", "track_id"])
    out["emb"] = list(E)
    out.to_pickle(cache)
    return out


def avec_morceau(emb: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    return emb.merge(pred[["frame", "track_id", "morceau"]], on=["frame", "track_id"], how="inner")


def coupes_oracle(pred: pd.DataFrame, gt: pd.DataFrame, run_min: int = 15) -> dict:
    """Coupes parfaites : là où le joueur annoté apparié change durablement (≥ `run_min` images). Borne haute, jamais utilisable."""
    from scorefoot.evaluation.metriques import appariements

    gf = dict(tuple(gt.groupby("frame")))
    lignes = []
    for f, q in pred.groupby("frame"):
        gg = gf.get(f)
        if gg is None:
            continue
        for i, j in appariements(gg[["x1", "y1", "x2", "y2"]].to_numpy(), q[["x1", "y1", "x2", "y2"]].to_numpy()):
            lignes.append((f, int(q.morceau.iloc[j]), int(gg.track_id.iloc[i])))
    m = pd.DataFrame(lignes, columns=["frame", "morceau", "joueur"]).sort_values(["morceau", "frame"])
    coupes = {}
    for mor, q in m.groupby("morceau"):
        F, J = q.frame.to_numpy(), q.joueur.to_numpy()
        runs, debut = [], 0
        for i in range(1, len(J) + 1):
            if i == len(J) or J[i] != J[i - 1]:
                runs.append((debut, i))
                debut = i
        longs = [r for r in runs if r[1] - r[0] >= run_min]
        cuts = []
        for a, b in zip(longs[:-1], longs[1:], strict=True):
            if J[a[0]] != J[b[0]]:
                cuts.append(int((F[a[1] - 1] + F[b[0]]) // 2))
        if cuts:
            coupes[mor] = cuts
    return coupes


def moyenne(E: np.ndarray) -> np.ndarray:
    v = E.mean(0)
    return v / np.linalg.norm(v)


def coupes_apparence(emb: pd.DataFrame, k: int, seuil: float, min_images: int) -> dict:
    """Images où couper chaque morceau : l'apparence moyenne des k crops avant diffère de celle des k crops après."""
    coupes = {}
    for m, q in emb.groupby("morceau"):
        q = q.sort_values("frame")
        E, F = np.stack(q.emb.to_numpy()), q.frame.to_numpy()
        if len(q) < 2 * k:
            continue
        score = np.full(len(q), 0.0)
        for i in range(k, len(q) - k + 1):
            score[i] = 1 - moyenne(E[i - k : i]) @ moyenne(E[i : i + k])
        choisis = []
        for i in np.argsort(-score):
            if score[i] < seuil:
                break
            if all(abs(i - j) >= max(k, min_images) for j in choisis):
                choisis.append(i)
        if choisis:
            coupes[m] = sorted(int((F[i - 1] + F[i]) // 2) for i in choisis)
    return coupes


def recoller_apparence(morceaux, fps, r, app, poids, seuil):
    """Comme `recoller`, avec un coût d'apparence ajouté et un rejet au-delà de `seuil` (distance 1 − cosinus)."""
    j = morceaux[morceaux.role == "joueur"]
    ids = j.index.to_numpy()
    cout = np.full((len(ids), len(ids)), INFINI)
    for a, ma in enumerate(ids):
        for b, mb in enumerate(ids):
            A, B = j.loc[ma], j.loc[mb]
            if ma == mb or A.equipe != B.equipe:
                continue
            ecart = B.debut - A.fin
            if ecart < -r.chevauchement_max_images or ecart > r.ecart_max_s * fps or B.debut <= A.debut or B.fin <= A.fin:
                continue
            distance = np.hypot(B.X0 - A.X1, B.Y0 - A.Y1)
            if distance > r.tolerance_m + r.vitesse_max_m_s * max(ecart, 1) / fps:
                continue
            c = distance + r.cout_par_seconde * abs(ecart) / fps
            if ma in app and mb in app:
                d = 1 - app[ma] @ app[mb]
                if d > seuil:
                    continue
                c += poids * d
            cout[a, b] = c
    lignes, colonnes = linear_sum_assignment(cout)
    suivant = {ids[a]: ids[b] for a, b in zip(lignes, colonnes, strict=True) if cout[a, b] < INFINI}
    precedents = set(suivant.values())
    chaine_de = {}
    for depart in morceaux.index:
        if depart in precedents:
            continue
        m = k = depart
        while k is not None:
            chaine_de[k] = m
            k = suivant.get(k)
    return chaine_de, suivant


def run(dossier: str, sequence: str, debut: int, variante: dict):
    d = Path(dossier)
    cfg = charger_config()
    r, fps = cfg.correction, 25.0
    video = str(RACINE / f"data/raw/soccertrack_v2/videos/{sequence}.mp4")
    tout = lire_table(d / "trajectoires.parquet", "trajectoires")
    pred = tout[tout.garde].drop(columns="garde")
    pistes = lire_table(d / "equipes.parquet", "equipes").set_index("track_id")
    stats = json.load(open(d / "resume_equipes.json"))["couleurs_equipes"]
    cache = d / "scores_couleur.pkl"
    if cache.exists():
        scores = pd.read_pickle(cache)
    else:
        scores = scores_couleur(extraire_couleurs(video, pred, r.pas_images, cfg.equipes), stats, r.score_max)
        scores.to_pickle(cache)
    pred, _ = decouper(pred, scores, pistes, fps, r)
    emb = embeddings(video, pred, d / "embeddings.pkl")
    if variante.get("coupe") or variante.get("oracle"):
        if variante.get("oracle"):
            frames_gt = sorted(tout.frame.unique())
            coupes = coupes_oracle(pred, charger_gt(str(GT), sequence, frames_gt))
        else:
            coupes = coupes_apparence(avec_morceau(emb, pred), variante["k"], variante["seuil_coupe"], variante["min_images"]
            )
        nouveau = pred.morceau.copy() * 1000
        for m, cuts in coupes.items():
            sel = pred.morceau == m
            nouveau[sel] = m * 1000 + np.searchsorted(cuts, pred.frame[sel], side="right")
        pred = pred.assign(morceau=nouveau)
    morceaux = resumer_morceaux(pred, pistes, n_bord=int(fps * r.bord_s))
    if variante.get("recolle"):
        app = {m: moyenne(np.stack(q.emb.to_numpy())) for m, q in avec_morceau(emb, pred).groupby("morceau")
               if len(q) >= variante["min_crops"]}  # fmt: skip
        chaine_de, suivant = recoller_apparence(morceaux, fps, r, app, variante["poids"], variante["seuil_recolle"])
    else:
        chaine_de, suivant = recoller(morceaux, fps, r)
    corrige, _ = renumeroter(appliquer(pred, morceaux, chaine_de, suivant), morceaux, chaine_de)
    frames = sorted(tout.frame.unique())
    g = charger_gt(str(GT), sequence, frames)
    e = evaluer(g, corrige, frames)
    return e, len(morceaux), len(suivant)


if __name__ == "__main__":
    dossier, sequence, debut = sys.argv[1], sys.argv[2], int(sys.argv[3])
    variantes = {
        "actuel (couleur + mouvement)": {},
    }
    for k, seuil in ((6, 0.45), (6, 0.55), (6, 0.65), (4, 0.55)):
        variantes[f"coupe k={k} seuil={seuil} + recollage"] = {
            "coupe": True, "k": k, "seuil_coupe": seuil, "min_images": 6,
            "recolle": True, "poids": 3.0, "seuil_recolle": 0.6, "min_crops": 3,
        }  # fmt: skip
    variantes["coupes parfaites (oracle) + recollage apparence"] = {
        "oracle": True, "recolle": True, "poids": 3.0, "seuil_recolle": 0.6, "min_crops": 3,
    }  # fmt: skip
    variantes["coupes parfaites (oracle) + recollage actuel"] = {"oracle": True}
    variantes = {k: v for k, v in variantes.items() if "oracle" in k or k.startswith("actuel")}
    for nom, v in variantes.items():
        e, n, s = run(dossier, sequence, debut, v)
        print("%-40s IDF1 %.4f IDR %.4f changements %3d en trop %.3f | %d morceaux, %d recollages" % (
            nom, e["IDF1_toutes_personnes"], e["rappel_identite_IDR"], e["changements_identifiant"],
            e["personnes_en_trop_par_image"], n, s), flush=True)  # fmt: skip
