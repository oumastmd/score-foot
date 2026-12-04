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

Mac Apple Silicon (la détection utilise le GPU du Mac, réglage `peripherique = "mps"` dans `configs/defaut.toml`), **Python 3.12**.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[recherche,dev]"
```

- `recherche` installe Ultralytics YOLO (⚠️ AGPL-3.0, recherche uniquement) et PyTorch ; `dev` installe pytest, ruff et l'outil `hf`. Le cœur du paquet n'en dépend pas.
- ffmpeg est fourni par le paquet `imageio-ffmpeg`, sans installation système.
- Les poids YOLO se téléchargent automatiquement dans `models/` au premier lancement.

## Organisation du code

Le code est un paquet Python, `src/scorefoot/`, avec une seule commande : `scorefoot`. Tous les seuils sont dans [configs/defaut.toml](configs/defaut.toml), avec leur unité et la mesure qui les justifie. Architecture détaillée : [docs/08-architecture-code.md](docs/08-architecture-code.md).

| Dossier | Contenu |
|---|---|
| `src/scorefoot/geometrie/` | Calibration pixels ↔ mètres |
| `src/scorefoot/detection/` | Interface des détecteurs, YOLO (recherche), cache des détections |
| `src/scorefoot/suivi/` | Filtre du terrain, ByteTrack, correction par la couleur (découpe et recollage) |
| `src/scorefoot/equipes/` | Couleur des maillots, classement en équipes, gardiens, arbitres |
| `src/scorefoot/evaluation/` | Mesures de précision (rappel, IDR, IDF1, changements d'identifiant) |
| `src/scorefoot/etapes/` | Les trois étapes du pipeline : lecture, calcul, écriture |
| `src/scorefoot/visu/` | Vidéos annotées et planches de vignettes |
| `src/scorefoot/schemas.py` | Contrats de données vérifiés entre les étapes |
| `src/scorefoot/manifest.py` | `manifest.json` : code, réglages, versions et entrées de chaque exécution |

## Données de test

Le projet utilise **SoccerTrack v2** (licence CC BY 4.0, voir [CREDITS.md](CREDITS.md)) : des matchs universitaires filmés par une caméra panoramique fixe, en 4096×1080 à 25 fps. Les vidéos et les annotations **ne sont pas dans ce dépôt**. Pour les télécharger et vérifier leur empreinte :

```bash
.venv/bin/hf auth login              # une fois : les points clés sont sur un dépôt à accès restreint
.venv/bin/scorefoot telecharger      # reprend après une coupure ; --verifier pour vérifier seulement
```

La liste des fichiers et leurs empreintes SHA-256 sont dans [tests/regression/donnees.json](tests/regression/donnees.json). Autres jeux de données : [docs/05-ressources-donnees.md](docs/05-ressources-donnees.md).

## Utilisation

```bash
.venv/bin/scorefoot -v pipeline \
    --video data/raw/soccertrack_v2/videos/117093.mp4 \
    --points-cles data/raw/soccertrack_v2_officiel/raw/117093/117093_keypoints.json \
    --debut 0 --duree 30 --dossier data/output/essai_117093 \
    --gt data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
```

`pipeline` enchaîne les trois étapes ; on peut aussi les lancer une par une avec `scorefoot suivi`, `scorefoot equipes` et `scorefoot correction`. Options communes : `--config` (un autre fichier de réglages), `--sans-video` (pas de vidéo annotée). Sans `--gt`, pas d'évaluation.

Sorties dans le dossier :

| Fichier | Étape | Contenu |
|---|---|---|
| `detections.parquet` + `.json` | suivi | Détections brutes en cache, avec les réglages qui les ont produites. `--recalculer` relance la détection |
| `trajectoires.parquet` | suivi | Positions en pixels et en mètres de chaque trajectoire |
| `resume.json` | suivi | Erreur de calibration, mesures de précision, temps de calcul |
| `suivi.mp4`, `apercu_milieu.jpg` | suivi | Vidéo annotée : joueurs gardés en couleur, personnes écartées en gris |
| `equipes.parquet`, `resume_equipes.json` | équipes | Équipe, rôle, couleur et pureté de chaque trajectoire |
| `equipes_planche.jpg` | équipes | Une vignette par trajectoire, rangées par classe |
| `equipes.mp4`, `equipes_apercu.jpg` | équipes | Bleu pour l'équipe A, rouge pour l'équipe B, jaune pour les arbitres |
| `trajectoires_corrigees.parquet`, `resume_correction.json` | correction | Une trajectoire par joueur (1 à 22), coupes, recollages, évaluation |
| `suivi_corrige.mp4`, `suivi_corrige_apercu.jpg` | correction | Vidéo du suivi corrigé |
| `manifest.json` | toutes | Commit, réglages, versions, empreintes des entrées et durée de chaque étape |

Compter environ 2 minutes de détection pour 30 s de vidéo, puis quelques secondes pour le reste.

## Tests

```bash
.venv/bin/pytest                 # tests unitaires et d'intégration : environ 2 s
.venv/bin/pytest -m regression   # non-régression vidéo sur les 5 extraits : environ 1 min
```

- `tests/unitaires/` : chaque fonction de calcul, sur des données fabriquées dont on connaît le résultat.
- `tests/integration/` : tout le pipeline sur une vidéo synthétique générée par le test, avec un faux détecteur.
- `tests/regression/` : les extraits de référence SoccerTrack v2 (voir ci-dessous).
- `SCOREFOOT_CONFIG=autre.toml .venv/bin/pytest` lance les tests avec un autre fichier de réglages.

## Tests de non-régression

À lancer **avant chaque commit qui touche au pipeline**. La commande relance les trois étapes sur les 5 extraits de référence et compare 8 mesures à [tests/regression/reference.json](tests/regression/reference.json). Une mesure qui se dégrade bloque (code de sortie 1).

```bash
.venv/bin/scorefoot regression --complet   # une fois : crée le cache des détections (10 à 12 min)
.venv/bin/scorefoot regression             # ensuite : environ 1 min
```

Si une mesure s'améliore, enregistrer la nouvelle référence avec `--mettre-a-jour`, dans le même commit, en expliquant pourquoi.

## Qualité du code

```bash
.venv/bin/ruff check src && .venv/bin/ruff format --check src
```

## Recherche

[scripts/test_detection.py](scripts/test_detection.py) compare `yolo11s` et `yolo11m` à plusieurs résolutions et en tuiles, sur une seule image, par rapport aux 22 joueurs annotés. C'est un script de recherche, hors du paquet.
