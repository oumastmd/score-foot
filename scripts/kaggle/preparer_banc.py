"""Prépare le banc d'essai des détecteurs pour Kaggle (et pour le Mac).

Crée data/kaggle/banc/ (non versionné) avec :
- images/<sequence>_<image>.jpg : 10 images par extrait de référence, réparties sur les 30 s (JPEG qualité 95) ;
- gt.parquet : les boîtes annotées de ces images ;
- points_cles/<sequence>.json : la calibration de chaque match ;
- code/ : notre paquet (src/scorefoot) et sa configuration ;
- dataset-metadata.json : description du dataset Kaggle privé (licence CC BY 4.0, citation de SoccerTrack v2).
Crée aussi data/kaggle/noyau/ : le script à lancer sur Kaggle et sa description (GPU, Internet).

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/kaggle/preparer_banc.py --utilisateur NOM_KAGGLE
"""

import argparse
import json
import shutil

import cv2

from scorefoot.config import RACINE
from scorefoot.io.soccertrack import charger_gt
from scorefoot.regression import EXTRAITS, GT, Extrait

IMAGES_PAR_EXTRAIT = 10
SLUG_DATASET = "score-foot-banc-detecteurs"
SLUG_NOYAU = "score-foot-banc-detecteurs-gpu"

DESCRIPTION = """Banc d'essai privé du projet score-foot : 50 images de 5 extraits de SoccerTrack v2, leurs boîtes \
annotées, la calibration du terrain et le code de détection du projet.

Données : SoccerTrack v2, Atom Scott et al., arXiv:2508.01802, \
https://huggingface.co/datasets/atomscott/soccertrack-v2, licence CC BY 4.0 \
(https://creativecommons.org/licenses/by/4.0/). Modifications : images extraites des vidéos et \
compressées en JPEG, annotations filtrées sur ces images."""


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--utilisateur", required=True, help="nom d'utilisateur Kaggle")
    args = a.parse_args()
    racine = RACINE / "data/kaggle"
    banc, noyau = racine / "banc", racine / "noyau"
    shutil.rmtree(banc, ignore_errors=True)
    shutil.rmtree(noyau, ignore_errors=True)
    (banc / "images").mkdir(parents=True)
    (banc / "points_cles").mkdir()
    noyau.mkdir(parents=True)

    gts = []
    for texte in EXTRAITS:
        x = Extrait.depuis_texte(texte)
        cap = cv2.VideoCapture(str(x.video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        f0 = int(round(x.debut_s * fps))
        frames = [f0 + int(i * 30 * fps / IMAGES_PAR_EXTRAIT) for i in range(IMAGES_PAR_EXTRAIT)]
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            _, img = cap.read()
            cv2.imwrite(str(banc / "images" / ("%s_%d.jpg" % (x.sequence, f))), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cap.release()
        g = charger_gt(GT, x.sequence, frames)
        gts.append(g[g.frame.isin(frames)].assign(sequence=x.sequence))
        shutil.copy(x.points_cles, banc / "points_cles" / ("%s.json" % x.sequence))
    import pandas as pd

    pd.concat(gts, ignore_index=True)[["sequence", "frame", "track_id", "x1", "y1", "x2", "y2"]].to_parquet(
        banc / "gt.parquet", index=False
    )

    shutil.copytree(RACINE / "src/scorefoot", banc / "code/src/scorefoot", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(RACINE / "configs", banc / "code/configs")
    json.dump(
        {
            "title": "score-foot banc detecteurs",
            "id": "%s/%s" % (args.utilisateur, SLUG_DATASET),
            "licenses": [{"name": "CC-BY-4.0"}],
            "description": DESCRIPTION,
        },
        open(banc / "dataset-metadata.json", "w"),
        indent=2,
        ensure_ascii=False,
    )

    # Noyau Kaggle : installe les détecteurs, puis lance le banc sur le GPU.
    script = """import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rfdetr==1.13.0", "ultralytics==8.4.226"], check=True)
import glob, os
banc = os.path.dirname(glob.glob("/kaggle/input/**/gt.parquet", recursive=True)[0])
os.chdir("/tmp")  # les poids téléchargés restent hors de /kaggle/working (seuls les résultats y vont)
subprocess.run([sys.executable, os.path.join(banc, "code", "banc_detecteurs.py"), "--banc", banc,
                "--sortie", "/kaggle/working/resultats_kaggle.json"], check=True)
"""
    shutil.copy(RACINE / "scripts/kaggle/banc_detecteurs.py", banc / "code/banc_detecteurs.py")
    (noyau / "lancer_banc.py").write_text(script)
    json.dump(
        {
            "id": "%s/%s" % (args.utilisateur, SLUG_NOYAU),
            "title": SLUG_NOYAU,
            "code_file": "lancer_banc.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": ["%s/%s" % (args.utilisateur, SLUG_DATASET)],
            "competition_sources": [],
            "kernel_sources": [],
        },
        open(noyau / "kernel-metadata.json", "w"),
        indent=2,
    )
    taille = sum(p.stat().st_size for p in banc.rglob("*") if p.is_file()) / 1e6
    print("Banc prêt : %s (%d images, %.1f Mo)" % (banc, len(list((banc / "images").glob("*.jpg"))), taille))
    print("Noyau prêt : %s" % noyau)


if __name__ == "__main__":
    main()
