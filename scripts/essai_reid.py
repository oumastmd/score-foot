"""Essai Re-ID (phase 4.7) : un modèle entraîné sur d'autres matchs sépare-t-il des coéquipiers d'un match jamais vu ?

Crops pris sur les boîtes ANNOTÉES (identité vraie). Entraînement : ResNet18 sans poids pré-entraînés (aucune
licence à craindre), classification des joueurs des matchs d'entraînement. Évaluation : sur le match de test,
trois blocs de 10 s ; un joueur = moyenne de ses embeddings dans un bloc ; rang 1 pour retrouver un joueur du
bloc i dans le bloc j, parmi ses seuls coéquipiers (hasard ≈ 9 %). Critère Go/No-Go : ≥ 60 %.

    .venv/bin/python scripts/essai_reid.py --entrainement 117093 118575 132877 --test 128058

Les crops sont gardés dans data/output/reid_essai/ (non versionné).
"""

import argparse
import time

import cv2
import numpy as np
import torch
from torch import nn

from scorefoot.config import RACINE
from scorefoot.equipes.classement import kmeans
from scorefoot.io.soccertrack import charger_gt

GT = RACINE / "data/raw/soccertrack_v2/annotations/boxes.parquet"
SORTIE = RACINE / "data/output/reid_essai"
H, W = 96, 48
DEBUT_TEST, FIN_TEST, PAS_TEST = 3000, 3750, 5
PAS_ENTRAINEMENT = 10


def extraire(seq: str, images: set[int]):
    """Crops (H, W, 3) de toutes les boîtes annotées des images demandées : (crops, joueur, image, hauteur)."""
    cache = SORTIE / f"{seq}_{min(images)}_{max(images)}_{len(images)}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["crops"], d["joueur"], d["image"], d["hauteur"]
    gt = charger_gt(str(GT), seq, sorted(images))
    par_image = dict(tuple(gt.groupby("frame")))
    cap = cv2.VideoCapture(str(RACINE / f"data/raw/soccertrack_v2/videos/{seq}.mp4"))
    crops, joueur, image, hauteur = [], [], [], []
    for f in range(max(images) + 1):
        if f not in images:
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok or f not in par_image:
            continue
        for r in par_image[f].itertuples():
            x1, y1, x2, y2 = (int(round(v)) for v in (r.x1, r.y1, r.x2, r.y2))
            c = img[max(y1, 0) : y2, max(x1, 0) : x2]
            if c.shape[0] < 12 or c.shape[1] < 6:
                continue
            crops.append(cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))
            joueur.append(int(r.track_id)), image.append(f), hauteur.append(c.shape[0])
    SORTIE.mkdir(parents=True, exist_ok=True)
    arr = (np.stack(crops), np.array(joueur), np.array(image), np.array(hauteur))
    np.savez(cache, crops=arr[0], joueur=arr[1], image=arr[2], hauteur=arr[3])
    return arr


def modele(n_ids: int) -> nn.Module:
    from torchvision.models import resnet18

    m = resnet18(weights=None)
    m.fc = nn.Sequential(nn.Linear(512, 256), nn.BatchNorm1d(256))
    m.classifieur = nn.Linear(256, n_ids, bias=False)
    return m


def vers_tenseur(x: np.ndarray, dev: str) -> torch.Tensor:
    t = torch.from_numpy(x[..., ::-1].copy()).permute(0, 3, 1, 2).float().div(255)  # BGR → RGB
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((t - mean) / std).contiguous().to(dev)


def augmenter(x: np.ndarray, rng) -> np.ndarray:
    """Petit décalage, luminosité, effacement partiel ; pas de retournement (les numéros sont asymétriques)."""
    out = np.empty_like(x)
    pad = np.pad(x, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")
    for i in range(len(x)):
        dy, dx = rng.integers(0, 9, 2)
        c = pad[i, dy : dy + H, dx : dx + W].astype(np.float32) * rng.uniform(0.8, 1.2)
        if rng.random() < 0.3:
            h, w = rng.integers(10, 30), rng.integers(8, 20)
            y, xx = rng.integers(0, H - h), rng.integers(0, W - w)
            c[y : y + h, xx : xx + w] = rng.uniform(0, 255, 3)
        out[i] = np.clip(c, 0, 255)
    return out


def entrainer(sequences: list[str], dev: str, epoques: int):
    morceaux, etiquettes, n = [], [], 0
    for seq in sequences:
        video = cv2.VideoCapture(str(RACINE / f"data/raw/soccertrack_v2/videos/{seq}.mp4"))
        fin = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        c, j, _, _ = extraire(seq, set(range(0, fin, PAS_ENTRAINEMENT)))
        morceaux.append(c)
        etiquettes.append(n + np.searchsorted(np.unique(j), j))
        n += len(np.unique(j))
        print("entraînement %s : %d crops, %d joueurs" % (seq, len(c), len(np.unique(j))), flush=True)
    X, y = np.concatenate(morceaux), np.concatenate(etiquettes)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = modele(n).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=5e-4)
    pas = epoques * (len(X) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=pas)
    perte = nn.CrossEntropyLoss(label_smoothing=0.1)
    t0 = time.time()
    for ep in range(epoques):
        m.train()
        ordre = rng.permutation(len(X))
        tot, bons = 0.0, 0
        for k in range(len(X) // 128):
            idx = ordre[k * 128 : (k + 1) * 128]
            xb = vers_tenseur(augmenter(X[idx], rng), dev)
            yb = torch.from_numpy(y[idx]).to(dev)
            emb = m(xb)
            logits = m.classifieur(nn.functional.normalize(emb, dim=1)) * 16
            loss = perte(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            bons += (logits.argmax(1) == yb).sum().item()
        n_pas = len(X) // 128
        print("époque %2d  perte %.3f  précision entraînement %.0f %%  (%.0f s)"
              % (ep + 1, tot / n_pas, 100 * bons / (128 * n_pas), time.time() - t0), flush=True)  # fmt: skip
    return m.eval()


def plan_equipes(crops, joueur):
    """Équipe de chaque joueur de test d'après la couleur du haut du maillot (instrument de mesure, 2 groupes)."""
    def hist(c):
        hsv = cv2.cvtColor(c[: H // 2], cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        return h / max(h.sum(), 1)

    ids = sorted(set(joueur.tolist()))
    X = np.array([np.median([hist(c) for c in crops[joueur == j][:40]], axis=0) for j in ids])
    centres = kmeans(X, np.ones(len(X)))
    return dict(zip(ids, np.linalg.norm(X[:, None] - centres[None], axis=2).argmin(1).tolist(), strict=True))


def evaluer(E, joueur, image, equipe, nom):
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    bloc = np.digitize(image, [DEBUT_TEST + 250, DEBUT_TEST + 500])
    joueurs = sorted(set(joueur.tolist()))
    protos = {}
    for b in range(3):
        for j in joueurs:
            choisis = (bloc == b) & (joueur == j)
            if choisis.any():
                protos[b, j] = E[choisis].mean(0)
    protos = {k: v / np.linalg.norm(v) for k, v in protos.items()}
    prototype, crop, hasard = [], [], []
    for bi, bj in ((0, 1), (0, 2), (1, 2)):
        for j in joueurs:
            cand = [k for k in joueurs if equipe[k] == equipe[j] and (bj, k) in protos]
            if j not in cand or (bi, j) not in protos:
                continue
            hasard.append(1 / len(cand))
            prototype.append(cand[int(np.argmax([protos[bi, j] @ protos[bj, k] for k in cand]))] == j)
            for e in E[(bloc == bi) & (joueur == j)][::5]:  # un crop sur cinq : requête = une seule image
                crop.append(cand[int(np.argmax([e @ protos[bj, k] for k in cand]))] == j)
    print("%-34s coéquipiers : prototype 10 s %.0f %%   un seul crop %.0f %%   (hasard %.0f %%)" % (
        nom, 100 * np.mean(prototype), 100 * np.mean(crop), 100 * np.mean(hasard)), flush=True)  # fmt: skip
    return float(np.mean(prototype))


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--entrainement", nargs="+", required=True)
    a.add_argument("--test", required=True)
    a.add_argument("--epoques", type=int, default=12)
    a.add_argument("--nom", default="modèle entraîné")
    a.add_argument("--enregistrer", help="chemin où garder les poids entraînés")
    args = a.parse_args()
    assert args.test not in args.entrainement, "le match de test ne doit pas servir à l'entraînement"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    crops, joueur, image, hauteur = extraire(args.test, set(range(DEBUT_TEST, FIN_TEST, PAS_TEST)))
    print("test %s : %d crops, hauteur médiane %d px" % (args.test, len(crops), np.median(hauteur)), flush=True)
    equipe = plan_equipes(crops, joueur)
    m = entrainer(args.entrainement, dev, args.epoques)
    if args.enregistrer:
        torch.save(m.state_dict(), args.enregistrer)
    with torch.no_grad():
        E = np.concatenate([m(vers_tenseur(crops[i : i + 256], dev)).cpu().numpy() for i in range(0, len(crops), 256)])
    evaluer(E, joueur, image, equipe, "%s (%s)" % (args.nom, "+".join(args.entrainement)))


if __name__ == "__main__":
    main()
