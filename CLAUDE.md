# score-foot

Ce fichier est lu automatiquement par Claude Code au début de chaque conversation ouverte dans ce dossier. Il permet de reprendre le projet sans l'historique de la conversation d'origine (3 décembre 2026).

## Langue et communication

- L'utilisateur écrit en **darija** (arabe marocain, souvent en lettres latines, mélangé à du français).
- **Toujours répondre en français**, de façon concise.

## Le projet en une phrase

À partir de la vidéo d'un match de football (caméra tactique, puis TV), produire automatiquement, sur le même suivi des joueurs :
- **module A, clips par joueur** : un clip pour chacune de ses actions, de quelques secondes avant la réception du ballon jusqu'à la passe, au tir ou à la perte de balle ;
- **module B, analyse tactique** : mini-carte, formation, bloc, pressing, physique et rapport de match.

**La version 1 est un outil local** (paquet Python `scorefoot`), sans SaaS. Ses fonctionnalités et l'ordre de travail sont dans [docs/00-version-1.md](docs/00-version-1.md) : toute nouvelle tâche doit y correspondre.

## Où trouver quoi

| Fichier | Contenu |
|---|---|
| [docs/00-version-1.md](docs/00-version-1.md) | **Fonctionnalités de la version 1, état, critères de réussite, ordre de travail** |
| [docs/01-idee-produit.md](docs/01-idee-produit.md) | Idée des deux modules, cibles, concurrents, modèle de prix |
| [docs/02-architecture-technique.md](docs/02-architecture-technique.md) | Pipeline de vision, vérification en cascade, schéma, stack |
| [docs/plus-tard/couts.md](docs/plus-tard/couts.md) | Version SaaS (hors version 1) : coûts par match (GPU, LLM) |
| [docs/plus-tard/juridique.md](docs/plus-tard/juridique.md) | Version SaaS (hors version 1) : droits sur les vidéos, RGPD, CNDP, CGU |
| [docs/05-ressources-donnees.md](docs/05-ressources-donnees.md) | Jeux de données vidéo de test, liens, procédure d'accès |
| [docs/06-etat-et-prochaines-etapes.md](docs/06-etat-et-prochaines-etapes.md) | **Ce qui est fait, ce qui attend l'utilisateur, la suite** |
| [docs/08-architecture-code.md](docs/08-architecture-code.md) | **Architecture cible du code** : paquet, contrats de données, suivi fiable, stratégie de tests |
| [docs/09-licences.md](docs/09-licences.md) | **Registre des licences** : ce qui est autorisé dans un produit commercial |
| [docs/10-plan-refonte.md](docs/10-plan-refonte.md) | **Plan de refonte par phases**, avec critères de fin |
| [docs/11-gpu-cloud.md](docs/11-gpu-cloud.md) | Comparaison des GPU dans le cloud (prix, offres) pour l'entraînement |
| [docs/12-controle-qualite-yolo.md](docs/12-controle-qualite-yolo.md) | **Règles d'usage de YOLO** : outil interne de contrôle qualité, jamais dans le produit ni dans les données |
| [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md) | Analyse de la vidéo SoccerTrack v2, premier test YOLO, plan d'analyse |
| [configs/defaut.toml](configs/defaut.toml) | **Tous les seuils** du pipeline, avec unité et justification. Aucun nombre magique dans le code |
| [src/scorefoot/](src/scorefoot/) | Le paquet : `geometrie`, `detection`, `suivi`, `equipes`, `evaluation`, `etapes`, `visu`, `config`, `schemas`, `manifest`, `regression`, `donnees`, `actions` (actions annotées alignées sur nos clips), `clips` (module A : fenêtres, montage ffmpeg, correspondance), `cli` |
| [src/scorefoot/cli.py](src/scorefoot/cli.py) | Commande unique `scorefoot` : `suivi`, `equipes`, `correction`, `pipeline`, `clips`, `regression`, `campagne`, `telecharger` |
| [tests/regression/](tests/regression/) | Données de test (`donnees.json`, empreintes) et **référence de non-régression** (`reference.json`) |
| [docs/13-kaggle.md](docs/13-kaggle.md) | **Campagnes sur Kaggle ou en local** : commandes, notebooks, GPU, étapes à faire une fois |
| [src/scorefoot/campagne/](src/scorefoot/campagne/) | Campagnes : étapes communes, exécuteur identique sur le Mac et sur Kaggle, lanceurs `local` et `kaggle` |
| [kaggle/](kaggle/) | Modèles de notebook Kaggle (`donnees.py`, `campagne.py` ; le code arrive par un dataset privé, Kaggle n'accède jamais à GitHub) et `requirements-kaggle.txt` |
| [scripts/test_detection.py](scripts/test_detection.py) | Recherche : compare plusieurs réglages de YOLO sur une image (hors du paquet) |
| [README.md](README.md) | Présentation du dépôt GitHub, installation, lancement du prototype |

## Organisation des dossiers (non versionnés)

| Dossier | Contenu |
|---|---|
| `data/raw/soccertrack_v2/` | Clip `117093.mp4` et annotations de suivi (miroir `trackbench/soccertrack_v2`) |
| `data/raw/soccertrack_v2_officiel/` | Actions, ballon et calibration du match 117093 (dépôt officiel gated `atomscott/soccertrack-v2`) |
| `data/output/` | Résultats : `analyse_117093/` (images de l'analyse), `prototype_117093/` (vidéo annotée, trajectoires, `resume.json`), `validation/` (un dossier par extrait, `resume_validation.json`) |
| `models/` | Poids YOLO téléchargés automatiquement (`yolo11s.pt`, `yolo11m.pt`), chemin réglé dans `configs/defaut.toml` |

## Dépôt git

- Dépôt GitHub : `https://github.com/oumastmd/score-foot`, branche `main`.
- On versionne le code, la configuration, la documentation, `pyproject.toml` et `tests/`. **On ne versionne jamais** `data/`, `models/`, `.venv/` ni `.claude/settings.local.json` (voir [.gitignore](.gitignore)).
- Ne faire de commit ou de push que si l'utilisateur le demande.

**Au début d'une nouvelle conversation, lire d'abord `docs/00-version-1.md` puis `docs/06-etat-et-prochaines-etapes.md`**, puis le mettre à jour à la fin de chaque étape importante.

## Décisions déjà prises (ne pas remettre en question sans raison)

1. Le cœur du système est un **pipeline de vision par ordinateur** (YOLO, ByteTrack, couleur d'équipe, OCR des numéros, Re-ID), pas un agent LLM.
2. L'orchestration est un **pipeline déterministe** (Python + file de tâches), pas un agent qui « décide ».
3. *(Version SaaS, hors version 1.)* La validation humaine est remplacée par une **vérification en trois niveaux** : règles de cohérence, puis vérification croisée entre modèles, puis LLM vision en cascade (Claude Haiku 5.5, puis Claude Opus 5.5) **uniquement sur les clips douteux**.
4. La plateforme **ne publie rien et ne conserve rien** : stockage temporaire pendant le traitement, clips remis uniquement à l'utilisateur qui a uploadé la vidéo, suppression automatique.
5. **Pas de réentraînement sur les vidéos des clients.** Les modèles s'améliorent avec nos propres vidéos de référence.
6. Cible de départ : **vidéos amateurs et d'académies en caméra tactique**. Les vidéos TV viendront ensuite.
7. **Exécution sur Kaggle (méthode standard, 5 décembre 2026)** : le Mac envoie le code dans le dataset privé `score-foot-code` (`git archive` du commit poussé, arbre propre exigé ; `--source dataset` pour une copie de travail), avec `code/SOURCE.json` (dépôt, commit, arbre propre). Lancement par l'outil `kaggle` en ligne de commande via `scorefoot campagne --ou kaggle`. **Jamais de clonage GitHub ni de secret `GITHUB_TOKEN` sur Kaggle**, et pas de lancement de notebook par le serveur MCP (il n'attache pas les données). Détails : [docs/13-kaggle.md](docs/13-kaggle.md).

## Environnement technique

- Mac **Apple M5 Pro** (arm64) : PyTorch peut utiliser le GPU via MPS.
- **Python 3.12** (Homebrew : `/opt/homebrew/bin/python3.12`). Environnement du projet : `.venv/`, créé avec `python3.12 -m venv .venv` puis `.venv/bin/pip install -e ".[detection,recherche,dev]"`. Commandes : `.venv/bin/scorefoot`, `.venv/bin/hf`, `.venv/bin/pytest`, `.venv/bin/ruff`.
  - Dépendances épinglées dans [pyproject.toml](pyproject.toml). Le cœur (`numpy`, `pandas`, `scipy`, `opencv-python`, `supervision`, `pyarrow`, `imageio-ffmpeg`) n'a que des licences permissives. L'option `recherche` ajoute `ultralytics` (AGPL) et `torch` ; l'option `dev` ajoute `pytest`, `ruff` et `huggingface_hub`.
  - Passage de Python 3.9 à 3.12 le 4 décembre 2026, avec résultats identiques à l'octet près sur les 5 extraits de référence.
- **ffmpeg** : il n'y a ni Homebrew ni ffmpeg système. On utilise le binaire fourni par `imageio-ffmpeg` (ffmpeg 7.1), dont le chemin s'obtient avec `imageio_ffmpeg.get_ffmpeg_exe()`.
- Serveur MCP **Kaggle** (`https://www.kaggle.com/mcp`, ajouté le 4 décembre 2026) : déclaré dans [.mcp.json](.mcp.json), connexion OAuth 2.0 par l'utilisateur avec `/mcp`. Sert à consulter Kaggle (quota GPU, état des notebooks, recherche) ; les notebooks se lancent avec l'outil `kaggle` (décision 7). Seul GPU : T4 x2 (le P100 est retiré par Kaggle, le TPU n'est pas utilisable par un pipeline PyTorch CUDA), 2 sessions GPU au plus. Authentification par jeton (OAuth ne transmet pas le compte) : le jeton est rangé par l'utilisateur dans `~/.kaggle/access_token` (droits 600, hors du dépôt), lu par l'outil `kaggle` ; `.mcp.json` l'envoie avec `${KAGGLE_API_TOKEN:-}`. L'application Claude ne lit pas `~/.zshrc` : la variable lui est transmise par `launchctl setenv KAGGLE_API_TOKEN "$(cat ~/.kaggle/access_token)"`, **à relancer après chaque redémarrage du Mac**, puis quitter et rouvrir Claude. Vérifié le 4 décembre 2026 : compte reconnu, quota de 30 h de GPU et 20 h de TPU par semaine. **Le jeton n'est jamais écrit dans un fichier du dépôt ni dans la conversation.** Outil en ligne de commande : `.venv/bin/kaggle`.
- Serveur MCP **GitHub** (`https://api.githubcopilot.com/mcp/`, ajouté le 5 décembre 2026) : déclaré dans [.mcp.json](.mcp.json) en **lecture seule** (`X-MCP-Readonly`, outils `context`, `repos`, `actions`). Jeton fine-grained personnel rangé par l'utilisateur dans `~/.github/mcp_token` (droits 600, hors du dépôt), transmis à l'application par `launchctl setenv GITHUB_MCP_TOKEN "$(cat ~/.github/mcp_token)"` (**à relancer après chaque redémarrage du Mac**, puis rouvrir Claude). Procédure : [docs/13-kaggle.md](docs/13-kaggle.md).
- Serveur MCP Hugging Face : déclaré dans [.mcp.json](.mcp.json). À la première ouverture, Claude Code demande de l'approuver, puis il faut s'authentifier avec `/mcp`. Il sert à **chercher** des datasets ; le **téléchargement** des données de test se fait avec `.venv/bin/scorefoot telecharger`.

## Règles de travail

- **Licences** : aucune dépendance AGPL, GPL liée au code, « non commercial » ou « recherche uniquement » dans le produit. **Ultralytics YOLO est AGPL-3.0** : recherche locale seulement, à remplacer (RF-DETR, Apache 2.0). Toute nouvelle bibliothèque, modèle ou dataset est d'abord ajouté à [docs/09-licences.md](docs/09-licences.md). **Toute ressource téléchargée ou utilisée est notée le jour même dans le « Journal des ressources réellement utilisées » de ce fichier**, et toute donnée sous CC BY est citée dans [CREDITS.md](CREDITS.md).
- **YOLO = contrôle qualité seulement** : le produit est 100 % RF-DETR + C-BIoU (Apache 2.0). YOLO11x ne sert qu'à **signaler** des désaccords pour une revue humaine (`scripts/qualite/`) ; aucune sortie de YOLO n'est jamais copiée dans des annotations, des données d'entraînement ou des modèles. Règles complètes : [docs/12-controle-qualite-yolo.md](docs/12-controle-qualite-yolo.md).
- **Tests** : toute modification du pipeline passe `.venv/bin/pytest` (unitaires + intégration, environ 2 s), `.venv/bin/pytest -m regression` (non-régression vidéo, environ 1 min, référence `tests/regression/reference.json`) et `.venv/bin/ruff check src tests`. Toute nouvelle fonction de calcul arrive avec ses tests unitaires. Une mesure qui se dégrade sur un seul extrait bloque le commit. Une mesure qui s'améliore met à jour `reference.json` dans le même commit.
- **Refonte** : suivre [docs/10-plan-refonte.md](docs/10-plan-refonte.md) phase par phase. Ne jamais mélanger « déplacer du code » et « changer son comportement » dans le même commit.
- **Pas de sur-réglage** : un seuil se règle sur les extraits de référence et se valide sur des extraits jamais utilisés pour le régler.

- Les vidéos vont dans `data/` (`data/raw/` pour les sources, `data/output/` pour les clips). Ne jamais les versionner : elles sont lourdes et soumises à licence.
- **Ne jamais demander ni afficher de token** (Hugging Face, Kaggle, Anthropic). L'utilisateur se connecte lui-même avec `hf auth login` ou un fichier de token Kaggle.
- **Ne pas accepter d'accord de licence ou de NDA à la place de l'utilisateur.** Pour SoccerNet, c'est lui qui accepte le NDA sur Hugging Face.
- SoccerNet est limité à la **recherche** par son NDA. Ses vidéos ne doivent jamais servir dans le produit commercial.
- Avant de lancer un traitement long ou coûteux (appels à l'API Claude sur beaucoup de clips), annoncer le coût estimé.
