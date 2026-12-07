# score-foot

Analyse automatique de vidéos de matchs de football filmés en caméra tactique : suivi des joueurs, équipes, puis **clips par joueur** et **analyse tactique**.

| | |
|---|---|
| Dépôt | [github.com/oumastmd/score-foot](https://github.com/oumastmd/score-foot) (privé), branche `main` |
| Cloner | `git clone git@github.com:oumastmd/score-foot.git` |
| Version | 0.1.0 (prototype de recherche) |
| Environnement | Mac Apple Silicon, Python 3.12 |
| Licence du code | Non définie pour l'instant (dépôt privé) |
| Mis à jour le | 4 décembre 2026 |

> ⚠️ **Licence d'une dépendance** : la détection utilise encore Ultralytics YOLO11, sous **AGPL-3.0**, incompatible avec un produit commercial fermé. Elle doit être remplacée avant tout usage commercial (phase 3 de la refonte). Voir [docs/09-licences.md](docs/09-licences.md).

## Objectif

À partir de la vidéo d'un match, produire automatiquement, sur le même suivi des joueurs :
- **module A, clips par joueur** : chacune de ses actions avec le ballon, de quelques secondes avant la réception jusqu'à la passe, au tir ou à la perte de balle ;
- **module B, analyse tactique** : mini-carte, formation, bloc, pressing, physique et rapport de match.

Fonctionnalités de la version 1 et ordre de travail : [docs/00-version-1.md](docs/00-version-1.md).

## État au 4 décembre 2026

Le code **détecte et suit les joueurs** sur un extrait de vidéo, **les range par équipe** (avec gardiens et arbitres) et **corrige le suivi** grâce à la couleur des maillots. Il ne produit **pas encore de clips ni d'analyse tactique** : ballon, possession, actions et montage restent à faire.

| Étape du pipeline | État |
|---|---|
| Calibration du terrain (pixels → mètres) | ⚠️ Avec les points clés **fournis par le dataset** ; calibration automatique à faire |
| Détection des joueurs et suivi | ✅ YOLO11 par défaut (à remplacer) ou RF-DETR (`moteur = "rfdetr"`), + ByteTrack |
| Équipes, gardiens, arbitres par la couleur des maillots | ⚠️ Exact sur 1 extrait sur 5, proche sur 2, faux sur 2 ; à fiabiliser |
| Correction du suivi par la couleur (découpe, recollage) | ✅ Améliore l'IDF1 sur 4 extraits sur 5 |
| Ballon, possession, découpe des actions | ❌ À faire |
| Clips par joueur, analyse tactique | ❌ À faire |

Refonte du code ([docs/10-plan-refonte.md](docs/10-plan-refonte.md)) :

| Phase | Contenu | État |
|---|---|---|
| 0 | Données de test vérifiées, cache des détections, non-régression | ✅ |
| 1 | Paquet `scorefoot` en Python 3.12, configuration, contrats de données, traçabilité | ✅ |
| 2 | Tests unitaires, intégration, non-régression dans pytest | ✅ |
| 3 | Remplacer YOLO11 (AGPL) par RF-DETR (Apache 2.0), et le tracker | ⏳ En cours : RF-DETR intégré, équivalent en moyenne mais pas encore au niveau sur tous les extraits |
| 4 | Fiabiliser les équipes et le suivi sur tous les extraits | À faire |

## Résultats actuels

Référence de non-régression du 4 décembre 2026 ([tests/regression/reference.json](tests/regression/reference.json)) : 5 extraits de 30 s de **SoccerTrack v2**, comparés aux annotations (IoU ≥ 0,5). Une image type devrait montrer **10 joueurs de champ + 1 gardien par équipe** et **1 arbitre central**.

| Extrait | Joueurs détectés | IDF1 brut → corrigé | Équipe A | Équipe B | Arbitres centraux | Trajectoires finales (22 joueurs) |
|---|---|---|---|---|---|---|
| 117093, 0:00 | 98,3 % | 0,86 → **0,97** | 10 + 1 ✅ | 10 + 1 ✅ | 1 ✅ | 24 |
| 117093, 2:00 | 92,1 % | 0,70 → **0,87** | 9 + 1 | 9 + 1 | 1 ✅ | 23 |
| 118575, 0:00 | 88,6 % | 0,70 → **0,77** | 7 + 1 ❌ | 8 + 1 ❌ | 4 ❌ | 27 |
| 128057, 0:00 | 98,1 % | 0,88 → 0,78 ⚠️ | 6 + 1 ❌ | 9 + 2 ❌ | 6 ❌ | 24 |
| 132877, 0:00 | 97,9 % | 0,92 → **0,95** | 10 + 1 ✅ | 11 + 1 | 0 | 23 |

Ce que montrent ces chiffres :
- **La détection est bonne** (88 à 98 % des joueurs trouvés) ; elle est plus faible quand l'action est groupée.
- **La correction par la couleur améliore le suivi** sur 4 extraits sur 5.
- **Le classement par équipe échoue sur 118575 et 128057** : des joueurs sont pris pour des arbitres et retirés. Sur 128057, la correction **dégrade** alors le suivi. C'est la priorité de la phase 4.
- Sur 117093 à 0:00, un réglage plus fin avait atteint un IDF1 de 0,99 avec exactement 22 trajectoires. Les réglages actuels, plus généraux, donnent 0,97 sur cet extrait mais fonctionnent mieux ailleurs.
- **Temps de calcul** (Mac, GPU MPS) : environ 0,18 s par image pour la détection, soit environ 2 min 20 pour 30 s de vidéo ; quelques secondes pour le reste.

Analyses détaillées : [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md) et [docs/00-version-1.md](docs/00-version-1.md).

## Installation

Mac Apple Silicon (la détection utilise le GPU du Mac, réglage `peripherique = "mps"` dans `configs/defaut.toml`), **Python 3.12**.

```bash
git clone git@github.com:oumastmd/score-foot.git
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
.venv/bin/pytest                          # 41 tests unitaires + 5 d'intégration : environ 2 s
.venv/bin/pytest -m regression            # non-régression vidéo sur les 5 extraits : environ 1 min
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
```

| Dossier | Contenu |
|---|---|
| `tests/unitaires/` | Chaque fonction de calcul, sur des données fabriquées dont on connaît le résultat. Un test est marqué « échec attendu » (`xfail`) : fragilité connue du classement, à corriger en phase 4 |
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
| [docs/plus-tard/](docs/plus-tard/) | Version SaaS (hors version 1) : coûts, juridique |

## Crédits

Données de test : SoccerTrack v2, Atom Scott et al., [arXiv:2508.01802](https://arxiv.org/abs/2508.01802), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Détails dans [CREDITS.md](CREDITS.md).
