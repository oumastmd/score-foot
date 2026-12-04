# score-foot

**Objectif :** à partir de la vidéo d'un match de football filmé en caméra tactique, produire automatiquement, sur le même suivi des joueurs :
- **des clips par joueur** : chacune de ses actions avec le ballon, de quelques secondes avant la réception jusqu'à la passe, au tir ou à la perte de balle ;
- **une analyse tactique** : mini-carte, formation, bloc, pressing, physique et rapport de match.

Les fonctionnalités de la version 1 et l'ordre de travail sont dans [docs/00-version-1.md](docs/00-version-1.md). L'architecture cible du code est dans [docs/08-architecture-code.md](docs/08-architecture-code.md), et le plan de refonte dans [docs/10-plan-refonte.md](docs/10-plan-refonte.md).

> ⚠️ **Licence** : le prototype utilise Ultralytics YOLO11, sous **AGPL-3.0**, incompatible avec un produit commercial fermé. Il doit être remplacé avant tout usage commercial. Voir [docs/09-licences.md](docs/09-licences.md).

**État :** prototype de recherche. Aujourd'hui, le code **détecte et suit les joueurs** sur un extrait de vidéo et **les range par équipe**. Il ne produit **pas encore de clips** : ballon, possession, actions et montage restent à faire.

La documentation détaillée est dans [docs/](docs/), et l'état d'avancement dans [docs/06-etat-et-prochaines-etapes.md](docs/06-etat-et-prochaines-etapes.md).

## Pipeline prévu

| # | Étape | État |
|---|---|---|
| 1 | Calibration du terrain (pixels → mètres) | ⚠️ Partiel : utilise les points clés **fournis par le dataset**. La calibration automatique n'existe pas encore |
| 2 | Détection des joueurs (YOLO) et suivi (ByteTrack) | ✅ Prototype sur 30 s |
| 3 | Équipes par la couleur des maillots, numéros par OCR, ré-identification | ⚠️ Partiel : équipes, gardiens et arbitres classés, suivi corrigé par la couleur. OCR et Re-ID à faire |
| 4 | Détection du ballon et de la possession, découpe des actions | ❌ À faire |
| 5 | Vérification des clips douteux par règles, puis par un LLM vision | ❌ À faire |
| 6 | Montage d'une vidéo par joueur (ffmpeg) | ❌ À faire |

Détails : [docs/02-architecture-technique.md](docs/02-architecture-technique.md).

## Résultats actuels

Clip `117093` de SoccerTrack v2, 30 s (750 images), comparé aux annotations de référence (IoU ≥ 0,5) :

| Mesure | Résultat |
|---|---|
| Joueurs détectés (rappel) | 98,3 % |
| Personnes en trop par image (surtout les arbitres) | 2,2 |
| Rappel d'identité (part du temps où chaque joueur garde son identifiant principal) | 89,7 % |
| Changements d'identifiant (22 joueurs) | 20 |
| Temps de calcul (Mac, MPS) | 0,15 à 0,25 s par image |

Le point faible est **l'identité** : des échanges quand les joueurs se croisent, surtout au fond du terrain.

**Équipes** : sur les mêmes 30 s, les 33 trajectoires sont bien classées (vérification visuelle) : équipe A (bleu), équipe B (blanc), les deux gardiens, l'arbitre et les arbitres assistants. On compte 10 joueurs de champ et 1 gardien par équipe sur une image type.

**Suivi corrigé par la couleur** : on coupe les trajectoires aux échanges entre adversaires, on recolle les morceaux et on retire les arbitres.

| Mesure | Suivi brut | Après correction |
|---|---|---|
| Rappel d'identité | 90,1 % | **98,6 %** |
| IDF1 | 0,86 | **0,99** |
| Personnes en trop par image | 2,2 | **0,03** |
| Trajectoires (22 joueurs) | 33 | **22** |

Les seuils sont réglés sur ce seul extrait de 30 s : ils restent à valider sur d'autres clips.

Analyse complète : [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md).

## Installation

Les scripts de détection utilisent `device="mps"` en dur : ils tournent **uniquement sur un Mac Apple Silicon**. Testé avec Python 3.9.6, celui du système macOS.

```bash
/usr/bin/python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Utilise bien `/usr/bin/python3` : si `python3` pointe vers un Python Homebrew récent (3.14 par exemple), `torch==2.8.0` ne s'installe pas.

- ffmpeg est fourni par le paquet `imageio-ffmpeg`, sans installation système.
- `scipy`, utilisé pour la calibration, est installé avec `ultralytics`.
- Les poids YOLO (`yolo11s.pt`, `yolo11m.pt`) se téléchargent automatiquement au premier lancement, dans le dossier courant. Lance donc les scripts depuis `models/`.

## Données de test

Le projet utilise **SoccerTrack v2** (licence CC BY 4.0) : des matchs universitaires filmés par une caméra panoramique fixe, en 4096×1080 à 25 fps. Les vidéos et les annotations **ne sont pas dans ce dépôt**.

1. Vidéo et boîtes de suivi de référence, depuis le miroir public :
   ```bash
   .venv/bin/hf download trackbench/soccertrack_v2 videos/117093.mp4 annotations/boxes.parquet \
       --repo-type dataset --local-dir data/raw/soccertrack_v2
   ```
2. Points clés du terrain (nécessaires pour la calibration), depuis le dépôt officiel. Il est **à accès restreint** : il faut accepter ses conditions sur Hugging Face, puis se connecter avec `hf auth login`.
   ```bash
   .venv/bin/hf download atomscott/soccertrack-v2 raw/117093/117093_keypoints.json \
       --repo-type dataset --local-dir data/raw/soccertrack_v2_officiel
   ```

Autres jeux de données et liste complète des fichiers : [docs/05-ressources-donnees.md](docs/05-ressources-donnees.md).

> SoccerTrack v2, Atom Scott et al., [arXiv:2508.01802](https://arxiv.org/abs/2508.01802). Données : [huggingface.co/datasets/atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2).

## Scripts

### `scripts/prototype_suivi.py` : détection, suivi et évaluation

```bash
mkdir -p models && cd models
../.venv/bin/python -I ../scripts/prototype_suivi.py \
    --video ../data/raw/soccertrack_v2/videos/117093.mp4 \
    --keypoints ../data/raw/soccertrack_v2_officiel/raw/117093/117093_keypoints.json \
    --debut 0 --duree 30 --sortie ../data/output/prototype_117093 \
    --gt ../data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
```

Options utiles : `--modele` (par défaut `yolo11m.pt`), `--imgsz` (par défaut 4096, la pleine résolution), `--marge` (par défaut 6 m de tolérance au-delà des lignes). Sans `--gt`, le script ne fait pas d'évaluation.

Sorties dans le dossier `--sortie` :
- `suivi.mp4` : vidéo annotée, avec les joueurs gardés en couleur et les personnes écartées en gris ;
- `apercu_milieu.jpg` : une image du milieu de l'extrait ;
- `trajectoires.parquet` : positions en pixels et en mètres de chaque trajectoire ;
- `resume.json` : erreur de calibration, mesures de précision et temps de calcul.

Compter 2 à 3 minutes pour 30 s de vidéo.

### `scripts/equipes.py` : équipes, gardiens et arbitres

À lancer après `prototype_suivi.py`, depuis la racine du dépôt. Il lit `trajectoires.parquet` dans le dossier de sortie du prototype.

```bash
.venv/bin/python -I scripts/equipes.py \
    --video data/raw/soccertrack_v2/videos/117093.mp4 \
    --dossier data/output/prototype_117093
```

Sorties dans le même dossier :
- `equipes.parquet` : équipe, rôle (joueur, gardien, arbitre, arbitre assistant), couleur et pureté de chaque trajectoire ;
- `equipes_planche.jpg` : une vignette par trajectoire, rangées par classe, pour vérifier d'un coup d'œil ;
- `equipes.mp4` et `equipes_apercu.jpg` : vidéo annotée (bleu pour l'équipe A, rouge pour l'équipe B, jaune pour les arbitres) ;
- `resume_equipes.json` : couleurs des équipes, comptes par classe.

`--sans-video` évite le rendu vidéo : il faut alors environ 7 s pour 30 s de match. Le seuil du premier tri (`--seuil-autre`, 23 par défaut) est sensible : voir l'analyse dans [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md).

### `scripts/correction_suivi.py` : correction du suivi par la couleur

À lancer après `equipes.py`, depuis la racine du dépôt.

```bash
.venv/bin/python -I scripts/correction_suivi.py \
    --video data/raw/soccertrack_v2/videos/117093.mp4 \
    --dossier data/output/prototype_117093 \
    --gt data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
```

Sorties dans le même dossier :
- `trajectoires_corrigees.parquet` : une trajectoire par joueur, numérotée de 1 à 22, avec son équipe et son rôle, sans les arbitres ;
- `suivi_corrige.mp4` et `suivi_corrige_apercu.jpg` : vidéo annotée ;
- `resume_correction.json` : coupes, recollages et, avec `--gt`, l'évaluation à chaque étape.

Le seuil principal est `--marge-min` (3,5 par défaut) : la force minimale d'une bascule de couleur pour couper une trajectoire. `--sans-video` évite le rendu vidéo.

### `scripts/regression.py` : test de non-régression

À lancer avant chaque commit qui touche au pipeline. Il relance suivi, équipes et correction sur les 5 extraits de référence (à partir des détections en cache) et compare 8 mesures à [tests/regression/reference.json](tests/regression/reference.json). Une mesure qui se dégrade bloque (code de sortie 1).

```bash
.venv/bin/python -I scripts/telecharger_donnees.py   # une fois : vidéos, annotations, points clés
.venv/bin/python -I scripts/regression.py --complet  # une fois : crée le cache des détections (10 à 12 min)
.venv/bin/python -I scripts/regression.py            # ensuite : environ 2 min
```

Si une mesure s'améliore, enregistrer la nouvelle référence avec `--mettre-a-jour` dans le même commit.

### `scripts/test_detection.py` : comparaison des réglages YOLO

Compare `yolo11s` et `yolo11m` à plusieurs résolutions et en tuiles, sur une seule image, par rapport aux 22 joueurs annotés.

```bash
mkdir -p ../data/output/analyse_117093   # depuis models/
../.venv/bin/python -I ../scripts/test_detection.py \
    ../data/raw/soccertrack_v2/videos/117093.mp4 \
    ../data/raw/soccertrack_v2/annotations/boxes.parquet 117093 3000 \
    ../data/output/analyse_117093
```
