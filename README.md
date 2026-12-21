# score-foot

Analyse automatique de vidéos de matchs de football filmés en caméra tactique : suivi des joueurs, équipes, puis **clips par joueur** et **analyse tactique**.

| | |
|---|---|
| Dépôt | [github.com/oumastmd/score-foot](https://github.com/oumastmd/score-foot) (public), branche `main` |
| Cloner | `git clone https://github.com/oumastmd/score-foot.git` |
| Version | 0.1.0 (prototype de recherche) |
| Environnement | Mac Apple Silicon, Python 3.12 |
| Licence du code | **Aucune licence open source n'est accordée pour l'instant** : tous droits réservés, code publié pour consultation et pour documenter la recherche |
| Mis à jour le | 21 décembre 2026 |

> ⚠️ **Licence d'une dépendance** : la détection utilise encore Ultralytics YOLO11, sous **AGPL-3.0**, incompatible avec un produit commercial fermé. Elle doit être remplacée avant tout usage commercial (phase 3 de la refonte). Voir [docs/09-licences.md](docs/09-licences.md).

## Objectif

À partir de la vidéo d'un match, produire automatiquement, sur le même suivi des joueurs :
- **module A, clips par joueur** : chacune de ses actions avec le ballon, de quelques secondes avant la réception jusqu'à la passe, au tir ou à la perte de balle ;
- **module B, analyse tactique** : mini-carte, formation, bloc, pressing, physique et rapport de match.

Fonctionnalités de la version 1 et ordre de travail : [docs/00-version-1.md](docs/00-version-1.md).

## État au 21 décembre 2026

Le code **détecte et suit les joueurs**, **les range par équipe** (avec gardiens et arbitres), **corrige le suivi** grâce à la couleur des maillots, lisse les positions, puis **produit un clip par joueur** (recadré sur le joueur) à partir d'une liste d'actions. **Le ballon n'est pas encore détecté de façon fiable** : les actions viennent donc, pour l'instant, des annotations officielles du jeu de données.

| Étape du pipeline | État |
|---|---|
| Calibration du terrain (pixels → mètres) | ⚠️ Avec les points clés **fournis par le jeu de données** ; calibration automatique à faire |
| Détection des joueurs et suivi | ✅ RF-DETR Medium en tuiles (Apache 2.0) + C-BIoU / OC-SORT ; YOLO11 reste seulement un outil de contrôle (AGPL) |
| Équipes, gardiens, arbitres par la couleur | ✅ Effectifs justes sur les extraits de réglage, validé sur des extraits jamais vus |
| Correction du suivi, positions lissées, vitesses | ✅ IDF1 moyen **0,887** sur 9 extraits ; 0,70 à 0,79 sur les 3 plus denses |
| Clips par joueur (A1 à A3) | ✅ Montage recadré, fusion d'identifiants ; critère « bon joueur » **79,2 %** (cible 80 %) avec les actions annotées |
| Ballon, possession, actions détectées | ❌ Détection du ballon insuffisante (27 à 50 % des actions) : voir [docs/14](docs/14-recherche-et-resultats.md) |
| Analyse tactique (mini-carte, bloc, physique, rapport) | ❌ À faire |

**La démarche complète, avec les tests faits, les chiffres et les raisons de chaque choix (y compris ce qui a été essayé puis écarté), est dans [docs/14-recherche-et-resultats.md](docs/14-recherche-et-resultats.md).**

Refonte du code ([docs/10-plan-refonte.md](docs/10-plan-refonte.md)) :

| Phase | Contenu | État |
|---|---|---|
| 0 à 2 | Données vérifiées, paquet `scorefoot`, configuration, contrats de données, tests, non-régression | ✅ |
| 3 | Remplacer YOLO11 (AGPL) par RF-DETR (Apache 2.0) et le tracker | ✅ RF-DETR + C-BIoU |
| 4 | Fiabiliser équipes et suivi, valider sur des extraits jamais vus | ✅ Critère IDF1 ≥ 0,90 atteint sur 6 extraits sur 9 ; Re-ID essayé et écarté |
| 4.9 à 4.13 | Module A (clips), ballon | ⚠️ Clips ✅ ; ballon non résolu |
| 5 | Entraîner un détecteur propre (ballon) | ⏳ Premier essai fait (TeamTrack), à poursuivre |

## Résultats actuels

IDF1 après correction, par extrait de 30 s de **SoccerTrack v2** (5 extraits de réglage et 4 jamais utilisés pour régler), comparé aux annotations (IoU ≥ 0,5) :

| Extrait | IDF1 | | Extrait | IDF1 |
|---|---|---|---|---|
| 117093, 0:00 | 0,992 | | 118576, 0:00 *(validation)* | 0,793 |
| 118576, 2:00 *(validation)* | 0,968 | | 118575, 0:00 | 0,785 |
| 128058, 0:00 *(validation)* | 0,972 | | 128058, 2:00 *(validation)* | 0,695 |
| 128057, 0:00 | 0,955 | | 117093, 2:00 | 0,869 |
| 132877, 0:00 | 0,955 | | **Moyenne des 9** | **0,887** |

Ce que montrent ces chiffres :
- **La détection est bonne** (rappel 98 à 99 % en tuiles) ; l'identité se dégrade dans les groupes serrés (coups de pied arrêtés).
- **Les essais pour réparer l'identité des joueurs** (continuité de mouvement, Re-ID par l'apparence) **n'ont rien apporté** une fois mesurés : détail et raisons dans [docs/14](docs/14-recherche-et-resultats.md).
- **Temps de calcul** (Mac, GPU MPS) : environ 0,3 s par image pour la détection en tuiles ; quelques secondes pour le reste.

Analyses détaillées : [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md) et [docs/00-version-1.md](docs/00-version-1.md).

## Installation

Mac Apple Silicon (la détection utilise le GPU du Mac, réglage `peripherique = "mps"` dans `configs/defaut.toml`), **Python 3.12**.

```bash
git clone https://github.com/oumastmd/score-foot.git
cd score-foot
python3.12 -m venv .venv
.venv/bin/pip install -e ".[detection,recherche,dev]"
```

- Le cœur du paquet n'a que des dépendances à licence permissive. `detection` ajoute RF-DETR (Apache 2.0) et PyTorch ; `recherche` ajoute Ultralytics YOLO (⚠️ AGPL-3.0, recherche uniquement) ; `dev` ajoute pytest, ruff et l'outil `hf`.
- Versions épinglées dans [pyproject.toml](pyproject.toml).
- ffmpeg est fourni par le paquet `imageio-ffmpeg`, sans installation système.
- Les poids YOLO se téléchargent automatiquement dans `models/` au premier lancement.

## Données de test

**SoccerTrack v2** (licence CC BY 4.0, usage commercial autorisé avec citation, voir [CREDITS.md](CREDITS.md)) : des matchs universitaires filmés par une caméra panoramique fixe, en 4096×1080 à 25 fps. Les vidéos et les annotations **ne sont pas dans ce dépôt**.

```bash
.venv/bin/hf auth login              # une fois : les points clés sont sur un dépôt à accès restreint
.venv/bin/scorefoot telecharger      # environ 1,2 Go ; reprend après une coupure ; --verifier pour vérifier seulement
```

Les 9 fichiers et leurs empreintes SHA-256 sont listés dans [tests/regression/donnees.json](tests/regression/donnees.json). Provenance de chaque ressource : [docs/09-licences.md](docs/09-licences.md).

## Utilisation

```bash
.venv/bin/scorefoot -v pipeline \
    --video data/raw/soccertrack_v2/videos/117093.mp4 \
    --points-cles data/raw/soccertrack_v2_officiel/raw/117093/117093_keypoints.json \
    --debut 0 --duree 30 --dossier data/output/essai_117093 \
    --gt data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
```

`pipeline` enchaîne les trois étapes ; on peut aussi les lancer une par une avec `scorefoot suivi`, `scorefoot equipes` et `scorefoot correction`. Options communes : `--config` (un autre fichier de réglages), `--sans-video` (pas de vidéo annotée). Sans `--gt`, pas d'évaluation. Tous les réglages (47) sont dans [configs/defaut.toml](configs/defaut.toml), avec leur unité et la mesure qui les justifie.

Sorties dans le dossier :

| Fichier | Étape | Contenu |
|---|---|---|
| `detections_<modèle>.parquet` + `.json` | suivi | Détections brutes en cache (un fichier par détecteur), avec les réglages qui les ont produites. `--recalculer` relance la détection |
| `trajectoires.parquet` | suivi | Positions en pixels et en mètres de chaque trajectoire |
| `resume.json` | suivi | Erreur de calibration, mesures de précision, temps de calcul |
| `suivi.mp4`, `apercu_milieu.jpg` | suivi | Vidéo annotée : joueurs gardés en couleur, personnes écartées en gris |
| `equipes.parquet`, `resume_equipes.json` | équipes | Équipe, rôle, couleur et pureté de chaque trajectoire |
| `equipes_planche.jpg` | équipes | Une vignette par trajectoire, rangées par classe |
| `equipes.mp4`, `equipes_apercu.jpg` | équipes | Bleu pour l'équipe A, rouge pour l'équipe B, jaune pour les arbitres |
| `trajectoires_corrigees.parquet`, `resume_correction.json` | correction | Trajectoires corrigées, numérotées à partir de 1, sans les arbitres ; coupes, recollages, évaluation |
| `suivi_corrige.mp4`, `suivi_corrige_apercu.jpg` | correction | Vidéo du suivi corrigé |
| `manifest.json` | toutes | Commit, réglages, versions, empreintes des entrées et durée de chaque étape |

### Campagnes : en local ou sur Kaggle (GPU)

Les traitements lourds (non-régression complète, banc des détecteurs, comparaison des trackers, contrôle qualité) sont regroupés en **campagnes**, exécutées par le même code sur le Mac et sur un GPU Kaggle :

```bash
.venv/bin/scorefoot campagne --ou local --rapide          # vérification en quelques minutes
.venv/bin/scorefoot campagne --ou kaggle --etapes banc trackers
.venv/bin/scorefoot campagne etat
.venv/bin/scorefoot campagne recuperer                     # résultats dans data/campagnes/
```

Sur Kaggle, le Mac envoie le code du commit exact dans un dataset privé (Kaggle n'accède jamais à GitHub) ; le notebook installe les mêmes versions et écrit les résultats légers dans `/kaggle/working/`. Mise en place : [docs/13-kaggle.md](docs/13-kaggle.md).

## Tests

```bash
.venv/bin/pytest                          # 118 tests unitaires et d'intégration : environ 3 s
.venv/bin/pytest -m regression            # non-régression vidéo sur les 5 extraits : environ 1 min
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
```

| Dossier | Contenu |
|---|---|
| `tests/unitaires/` | Chaque fonction de calcul, sur des données fabriquées dont on connaît le résultat. Dont le classement par équipe, les clips, l'alignement des actions et le ballon |
| `tests/integration/` | Tout le pipeline sur une vidéo synthétique générée par le test, avec un faux détecteur |
| `tests/regression/` | Les 5 extraits SoccerTrack v2 : 8 mesures par extrait, comparées à `reference.json` avec une tolérance |

**Règle** : tout changement du pipeline passe ces trois commandes avant d'être commité. Une mesure qui se dégrade sur un seul extrait bloque. Si une mesure s'améliore, enregistrer la nouvelle référence avec `scorefoot regression --mettre-a-jour` dans le même commit, en expliquant pourquoi.

Le cache des détections des 5 extraits se crée une fois avec `.venv/bin/scorefoot regression --complet` (10 à 12 min). `SCOREFOOT_CONFIG=autre.toml .venv/bin/pytest` lance les tests avec un autre fichier de réglages.

## Organisation du code

Un paquet Python, `src/scorefoot/`, et une seule commande : `scorefoot`. Architecture détaillée : [docs/08-architecture-code.md](docs/08-architecture-code.md).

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
| `src/scorefoot/regression.py`, `donnees.py`, `cli.py` | Non-régression, téléchargement des données, ligne de commande |
| `scripts/comparer_detecteurs.py` | Recherche : compare des détecteurs (YOLO, RF-DETR en image entière ou en tuiles) sur 50 images : rappel, détections en plus, temps |
| `scripts/video_validation.py` | Vidéo de contrôle du suivi : chaque changement d'identifiant entouré en rouge, planche avant/après, liste horodatée |
| `scripts/test_detection.py` | Recherche : compare des réglages de YOLO sur une image |

## Documentation

| Fichier | Contenu |
|---|---|
| [docs/00-version-1.md](docs/00-version-1.md) | Fonctionnalités de la version 1, état, critères de réussite, ordre de travail |
| [docs/01-idee-produit.md](docs/01-idee-produit.md) | Idée des deux modules, cibles, concurrents, modèle de prix |
| [docs/02-architecture-technique.md](docs/02-architecture-technique.md) | Pipeline du produit complet |
| [docs/05-ressources-donnees.md](docs/05-ressources-donnees.md) | Jeux de données vidéo de test |
| [docs/06-etat-et-prochaines-etapes.md](docs/06-etat-et-prochaines-etapes.md) | Journal du projet |
| [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md) | Analyses et mesures sur les vidéos de test |
| [docs/08-architecture-code.md](docs/08-architecture-code.md) | Architecture du code et stratégie de tests |
| [docs/09-licences.md](docs/09-licences.md) | Registre des licences et journal des ressources utilisées |
| [docs/10-plan-refonte.md](docs/10-plan-refonte.md) | Plan de refonte par phases, avec critères de fin |
| [docs/11-gpu-cloud.md](docs/11-gpu-cloud.md) | GPU dans le cloud pour l'entraînement : prix et offres comparés |
| [docs/12-controle-qualite-yolo.md](docs/12-controle-qualite-yolo.md) | YOLO comme outil interne de contrôle qualité : règles et alertes |
| [docs/13-kaggle.md](docs/13-kaggle.md) | Campagnes sur Kaggle ou en local : commandes, notebooks, mise en place |
| [docs/14-recherche-et-resultats.md](docs/14-recherche-et-resultats.md) | **La recherche menée : tests, chiffres, choix et raisons, essais écartés** |
| [docs/plus-tard/](docs/plus-tard/) | Version SaaS (hors version 1) : coûts, juridique |

## Crédits

Données de test : SoccerTrack v2, Atom Scott et al., [arXiv:2508.01802](https://arxiv.org/abs/2508.01802), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Détails dans [CREDITS.md](CREDITS.md).
