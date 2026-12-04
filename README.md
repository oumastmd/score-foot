# score-foot

À partir de la vidéo d'un match de football filmé en caméra tactique, produire automatiquement **un clip par joueur pour chacune de ses actions avec le ballon**, depuis quelques secondes avant la réception jusqu'à la passe, au tir ou à la perte de balle.

Projet en phase de prototype. La documentation détaillée est dans [docs/](docs/), et l'état d'avancement dans [docs/06-etat-et-prochaines-etapes.md](docs/06-etat-et-prochaines-etapes.md).

## Principe

Pipeline de vision par ordinateur déterministe :

1. calibration du terrain (passage des pixels aux mètres) ;
2. détection des joueurs (YOLO) et suivi (ByteTrack) ;
3. équipes par la couleur des maillots, numéros par OCR, ré-identification ;
4. détection du ballon et de la possession, puis découpe des actions ;
5. vérification des clips douteux par règles, puis par un LLM vision ;
6. montage d'une vidéo par joueur (ffmpeg).

Voir [docs/02-architecture-technique.md](docs/02-architecture-technique.md).

## État actuel

Les étapes 1 et 2 sont prototypées sur un clip de test de 30 s : 98 % des joueurs détectés, et 90 % du temps chaque joueur garde le même identifiant. Résultats et analyse dans [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md).

## Installation

Testé sur Mac Apple Silicon, Python 3.9, avec le GPU via MPS.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

ffmpeg est fourni par le paquet `imageio-ffmpeg`.

## Données de test

Le projet utilise **SoccerTrack v2** (licence CC BY 4.0) : des matchs universitaires filmés par une caméra panoramique fixe. Voir [docs/05-ressources-donnees.md](docs/05-ressources-donnees.md) pour le téléchargement. Les vidéos et les annotations ne sont pas incluses dans ce dépôt.

> SoccerTrack v2, Atom Scott et al., [arXiv:2508.01802](https://arxiv.org/abs/2508.01802). Données : [huggingface.co/datasets/atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2).

## Lancer le prototype de suivi

```bash
mkdir -p models && cd models
../.venv/bin/python -I ../scripts/prototype_suivi.py \
    --video ../data/raw/soccertrack_v2/videos/117093.mp4 \
    --keypoints ../data/raw/soccertrack_v2_officiel/raw/117093/117093_keypoints.json \
    --debut 0 --duree 30 --sortie ../data/output/prototype_117093 \
    --gt ../data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
```

Sorties : `suivi.mp4` (vidéo annotée), `trajectoires.parquet` (positions en pixels et en mètres), `resume.json` (mesures de précision et temps de calcul).
