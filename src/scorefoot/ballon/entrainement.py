"""Affinage de RF-DETR (Apache 2.0, tailles nano à large) pour détecter le ballon, sur le jeu TeamTrack.

    python -m scorefoot.ballon.entrainement --sortie data/output/ballon [--installer] [--max-clips 2 --epoques 1]

Étapes : (1) tuiles COCO depuis les clips MOT (`donnees.py`), (2) entraînement à partir des poids COCO,
(3) poids dans `<sortie>/modele/`. Les clips `test` de TeamTrack ne servent jamais ici.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scorefoot.ballon import donnees
from scorefoot.config import RACINE

TAILLES = {"nano", "small", "medium", "large"}  # Apache 2.0 ; les tailles XL et 2XL ne le sont pas
DEPENDANCES = "rfdetr[train]==1.13.0"  # entraînement seulement : jamais dans l'environnement du pipeline (.venv)
GARDES = ["checkpoint_best_total.pth", "metrics.csv", "training_config.json"]  # le reste (environ 940 Mo) est jeté


def racine_teamtrack() -> Path:
    """Sur Kaggle, le jeu attaché (/kaggle/input) ; sur le Mac, data/raw/teamtrack."""
    return Path("/kaggle/input") if Path("/kaggle/input").exists() else RACINE / "data/raw/teamtrack"


def installer_dependances() -> None:
    """Installe toujours `rfdetr[train]` : un paquet présent (pytorch_lightning sur Kaggle) ne suffit pas."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", DEPENDANCES], check=True)


def clips_teamtrack(racine: Path, decoupe: str, vue: str = "soccer_side") -> list[tuple[Path, Path]]:
    """(vidéo, gt.txt) de chaque clip d'une découpe, où qu'ils soient rangés sous `racine`."""
    clips = []
    for gt in sorted(racine.rglob(f"{vue}/{decoupe}/*/gt/gt.txt")):
        video = gt.parent.parent / "img1.mp4"
        if video.exists():
            clips.append((video, gt))
    return clips


def entrainer(racine_teamtrack: Path, sortie: Path, taille_modele: str, tuile: int, epoques: int, lot: int,
              pas: int, max_clips: int | None) -> dict:  # fmt: skip
    if taille_modele not in TAILLES:
        raise ValueError("Taille %r interdite : seules %s sont sous Apache 2.0." % (taille_modele, sorted(TAILLES)))
    t0 = time.time()
    decoupes = {d: clips_teamtrack(racine_teamtrack, d) for d in ("train", "val")}
    if max_clips:
        decoupes = {d: c[:max_clips] for d, c in decoupes.items()}
    if not decoupes["train"]:
        raise SystemExit("Aucun clip d'entraînement sous %s (vue soccer_side)" % racine_teamtrack)
    jeu = Path(tempfile.mkdtemp(prefix="ballon_jeu_"))  # milliers d'images : hors des résultats
    bilan = donnees.construire({"train": decoupes["train"], "valid": decoupes["val"] or decoupes["train"][:1]}, jeu,
                               taille=tuile, pas=pas)  # fmt: skip
    print("Jeu :", json.dumps(bilan), "(%.0f s)" % (time.time() - t0), flush=True)

    import rfdetr

    modele = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium,
              "large": rfdetr.RFDETRLarge}[taille_modele]()  # fmt: skip
    peripherique = os.environ.get("SCOREFOOT_PERIPHERIQUE")  # cuda sur Kaggle (un seul GPU), mps sur le Mac
    modele.train(dataset_dir=str(jeu), epochs=epoques, batch_size=lot, grad_accum_steps=max(1, 16 // lot),
                 output_dir=str(sortie / "modele"), resolution=tuile - tuile % 32, class_names=["ballon"],
                 num_workers=2, tensorboard=False, progress_bar=False,
                 **({"device": peripherique} if peripherique else {}))  # fmt: skip
    for f in (sortie / "modele").iterdir():
        if f.name not in GARDES:
            f.unlink() if f.is_file() else shutil.rmtree(f)
    shutil.rmtree(jeu, ignore_errors=True)
    resume = {"modele": taille_modele, "tuile": tuile, "epoques": epoques, "jeu": bilan,
              "duree_s": round(time.time() - t0)}  # fmt: skip
    json.dump(resume, open(sortie / "resume.json", "w"), indent=2)
    return resume


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--teamtrack", help="racine du jeu TeamTrack (par défaut /kaggle/input ou data/raw/teamtrack)")
    a.add_argument("--sortie", required=True)
    a.add_argument("--modele", default="medium", choices=sorted(TAILLES))
    a.add_argument("--tuile", type=int, default=640)
    a.add_argument("--epoques", type=int, default=10)
    a.add_argument("--lot", type=int, default=8)
    a.add_argument("--pas", type=int, default=5, help="une image sur N de chaque clip")
    a.add_argument("--max-clips", type=int, help="essai court : au plus N clips par découpe")
    a.add_argument("--installer", action="store_true", help="installe les dépendances d'entraînement si besoin")
    args = a.parse_args()
    if args.installer:
        installer_dependances()
    racine = Path(args.teamtrack) if args.teamtrack else racine_teamtrack()
    entrainer(racine, Path(args.sortie), args.modele, args.tuile, args.epoques, args.lot, args.pas, args.max_clips)


if __name__ == "__main__":
    main()
