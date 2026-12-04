"""Mesures de précision du suivi par rapport aux annotations de référence."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre deux ensembles de boîtes x1, y1, x2, y2 : matrice (len(a), len(b)).

    Même calcul que `torchvision.ops.box_iou`, sans dépendre de torch.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    aire_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    aire_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    hg = np.maximum(a[:, None, :2], b[None, :, :2])
    bd = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bd - hg, 0, None).prod(axis=2)
    return inter / (aire_a[:, None] + aire_b[None, :] - inter)


def appariements(gt_xyxy: np.ndarray, pred_xyxy: np.ndarray, seuil: float = 0.5) -> list[tuple[int, int]]:
    """Appariement optimal (algorithme hongrois) entre boîtes annotées et prédites, IoU ≥ seuil."""
    if len(gt_xyxy) == 0 or len(pred_xyxy) == 0:
        return []
    m = iou(gt_xyxy, pred_xyxy)
    lignes, colonnes = linear_sum_assignment(-m)
    return [(i, j) for i, j in zip(lignes, colonnes, strict=True) if m[i, j] >= seuil]


def evaluer(gt: pd.DataFrame, pred: pd.DataFrame, frames, seuil: float = 0.5) -> dict:
    """Rappel de détection, identité (IDR, IDF1) et changements d'identifiant.

    `gt` et `pred` : colonnes frame, track_id, x1, y1, x2, y2.
    - IDR : part des boîtes annotées attribuées à l'identifiant principal du joueur ;
    - IDF1 : la même chose en tenant compte aussi des personnes en trop ;
    - changements : nombre de fois où un joueur annoté passe d'un identifiant à un autre.
    """
    gt_par_image = {f: g for f, g in gt.groupby("frame")}
    pred_par_image = {f: p for f, p in pred.groupby("frame")}
    n_gt = n_pred = n_ok = 0
    paires = []
    for f in frames:
        g = gt_par_image.get(f, gt.iloc[:0])
        p = pred_par_image.get(f, pred.iloc[:0])
        n_gt += len(g)
        n_pred += len(p)
        for i, j in appariements(g[["x1", "y1", "x2", "y2"]].to_numpy(), p[["x1", "y1", "x2", "y2"]].to_numpy(), seuil):
            n_ok += 1
            paires.append((f, int(g.track_id.iloc[i]), int(p.track_id.iloc[j])))
    paires = pd.DataFrame(paires, columns=["frame", "gt_id", "pred_id"])

    # Identité : chaque joueur annoté reçoit au plus un identifiant prédit (affectation globale).
    compte = paires.groupby(["gt_id", "pred_id"]).size().unstack(fill_value=0)
    lignes, colonnes = linear_sum_assignment(-compte.to_numpy())
    idtp = int(compte.to_numpy()[lignes, colonnes].sum())

    changements, ids_par_joueur = 0, []
    for _, s in paires.sort_values("frame").groupby("gt_id"):
        ids = s.pred_id.to_numpy()
        changements += int((ids[1:] != ids[:-1]).sum())
        ids_par_joueur.append(len(set(ids)))

    return {
        "images": len(frames),
        "rappel_detection": n_ok / n_gt,
        "personnes_en_trop_par_image": (n_pred - n_ok) / len(frames),
        "rappel_identite_IDR": idtp / n_gt,
        "IDF1_toutes_personnes": 2 * idtp / (n_gt + n_pred),
        "changements_identifiant": changements,
        "identifiants_par_joueur_moyenne": float(np.mean(ids_par_joueur)),
        "identifiants_par_joueur_max": int(np.max(ids_par_joueur)),
    }
