# score-foot

Ce fichier est lu automatiquement par Claude Code au début de chaque conversation ouverte dans ce dossier. Il permet de reprendre le projet sans l'historique de la conversation d'origine (3 décembre 2026).

## Langue et communication

- L'utilisateur écrit en **darija** (arabe marocain, souvent en lettres latines, mélangé à du français).
- **Toujours répondre en français**, de façon concise.

## Le projet en une phrase

À partir de la vidéo d'un match de football (caméra tactique, puis TV), produire automatiquement, sur le même suivi des joueurs :
- **module A, clips par joueur** : un clip pour chacune de ses actions, de quelques secondes avant la réception du ballon jusqu'à la passe, au tir ou à la perte de balle ;
- **module B, analyse tactique** : mini-carte, formation, bloc, pressing, physique et rapport de match.

**La version 1 est un outil local** (scripts Python), sans SaaS. Ses fonctionnalités et l'ordre de travail sont dans [docs/00-version-1.md](docs/00-version-1.md) : toute nouvelle tâche doit y correspondre.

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
| [docs/07-analyse-video-test.md](docs/07-analyse-video-test.md) | Analyse de la vidéo SoccerTrack v2, premier test YOLO, plan d'analyse |
| [scripts/test_detection.py](scripts/test_detection.py) | Compare plusieurs réglages de YOLO sur une image, par rapport aux annotations |
| [scripts/prototype_suivi.py](scripts/prototype_suivi.py) | Prototype : calibration, détection, filtre du terrain, suivi ByteTrack, vidéo annotée, évaluation |
| [scripts/equipes.py](scripts/equipes.py) | Équipes, gardiens et arbitres par la couleur des maillots, à partir des trajectoires du prototype |
| [scripts/telecharger_donnees.py](scripts/telecharger_donnees.py) | Télécharge et vérifie (SHA-256) les fichiers de test listés dans `tests/regression/donnees.json` |
| [scripts/regression.py](scripts/regression.py) | **Test de non-régression** : relance le pipeline sur les 5 extraits et compare à `tests/regression/reference.json` |
| [scripts/valider.py](scripts/valider.py) | Enchaîne suivi, équipes et correction sur plusieurs extraits et résume les résultats |
| [scripts/correction_suivi.py](scripts/correction_suivi.py) | Correction du suivi par la couleur : découpe aux échanges entre adversaires, recollage, retrait des arbitres, évaluation |
| [README.md](README.md) | Présentation du dépôt GitHub, installation, lancement du prototype |

## Organisation des dossiers (non versionnés)

| Dossier | Contenu |
|---|---|
| `data/raw/soccertrack_v2/` | Clip `117093.mp4` et annotations de suivi (miroir `trackbench/soccertrack_v2`) |
| `data/raw/soccertrack_v2_officiel/` | Actions, ballon et calibration du match 117093 (dépôt officiel gated `atomscott/soccertrack-v2`) |
| `data/output/` | Résultats : `analyse_117093/` (images de l'analyse), `prototype_117093/` (vidéo annotée, trajectoires, `resume.json`), `validation/` (un dossier par extrait, `resume_validation.json`) |
| `models/` | Poids YOLO téléchargés automatiquement (`yolo11s.pt`, `yolo11m.pt`). Lancer les scripts depuis ce dossier |

## Dépôt git

- Dépôt GitHub : `https://github.com/oumastmd/score-foot`, branche `main`.
- On versionne le code, la documentation et `requirements.txt`. **On ne versionne jamais** `data/`, `models/`, `.venv/` ni `.claude/settings.local.json` (voir [.gitignore](.gitignore)).
- Ne faire de commit ou de push que si l'utilisateur le demande.

**Au début d'une nouvelle conversation, lire d'abord `docs/00-version-1.md` puis `docs/06-etat-et-prochaines-etapes.md`**, puis le mettre à jour à la fin de chaque étape importante.

## Décisions déjà prises (ne pas remettre en question sans raison)

1. Le cœur du système est un **pipeline de vision par ordinateur** (YOLO, ByteTrack, couleur d'équipe, OCR des numéros, Re-ID), pas un agent LLM.
2. L'orchestration est un **pipeline déterministe** (Python + file de tâches), pas un agent qui « décide ».
3. *(Version SaaS, hors version 1.)* La validation humaine est remplacée par une **vérification en trois niveaux** : règles de cohérence, puis vérification croisée entre modèles, puis LLM vision en cascade (Claude Haiku 5.5, puis Claude Opus 5.5) **uniquement sur les clips douteux**.
4. La plateforme **ne publie rien et ne conserve rien** : stockage temporaire pendant le traitement, clips remis uniquement à l'utilisateur qui a uploadé la vidéo, suppression automatique.
5. **Pas de réentraînement sur les vidéos des clients.** Les modèles s'améliorent avec nos propres vidéos de référence.
6. Cible de départ : **vidéos amateurs et d'académies en caméra tactique**. Les vidéos TV viendront ensuite.

## Environnement technique

- Mac **Apple M5 Pro** (arm64) : PyTorch peut utiliser le GPU via MPS.
- Python système **3.9.6** (`/usr/bin/python3`). Sur certains Mac, `python3` pointe vers un Python Homebrew plus récent (3.14) avec lequel torch 2.8 ne s'installe pas : créer le `.venv` avec `/usr/bin/python3 -m venv .venv`. Environnement virtuel du projet : `.venv/`, utilisable avec `.venv/bin/python` et `.venv/bin/hf`.
  - Paquets installés : voir [requirements.txt](requirements.txt). Les principaux sont `torch` 2.8.0 (MPS testé et fonctionnel), `ultralytics` 8.4.226, `supervision` 0.29.1, `opencv-python`, `imageio-ffmpeg`, `pandas`, `pyarrow`, `huggingface_hub` 1.8.0 (commande `hf`) et `SoccerNet`.
  - Python 3.9 bloque certaines versions récentes (par exemple `huggingface_hub` 2.x). Si une bibliothèque demande un Python plus récent, recréer le `.venv` en Python 3.11 ou plus avec `uv` (déjà installé dans `~/.local/bin/uv`).
- **ffmpeg** : il n'y a ni Homebrew ni ffmpeg système. On utilise le binaire fourni par `imageio-ffmpeg` (ffmpeg 7.1), dont le chemin s'obtient avec `imageio_ffmpeg.get_ffmpeg_exe()`.
- Serveur MCP Hugging Face : déclaré dans [.mcp.json](.mcp.json). À la première ouverture, Claude Code demande de l'approuver, puis il faut s'authentifier avec `/mcp`. Il sert à **chercher** des datasets ; le **téléchargement** se fait avec `.venv/bin/hf download`.

## Règles de travail

- **Licences** : aucune dépendance AGPL, GPL liée au code, « non commercial » ou « recherche uniquement » dans le produit. **Ultralytics YOLO est AGPL-3.0** : recherche locale seulement, à remplacer (RF-DETR, Apache 2.0). Toute nouvelle bibliothèque, modèle ou dataset est d'abord ajouté à [docs/09-licences.md](docs/09-licences.md). **Toute ressource téléchargée ou utilisée est notée le jour même dans le « Journal des ressources réellement utilisées » de ce fichier**, et toute donnée sous CC BY est citée dans [CREDITS.md](CREDITS.md).
- **Tests** : toute modification du pipeline passe les tests unitaires et le test de non-régression vidéo (`tests/regression/reference.json`). Une mesure qui se dégrade sur un seul extrait bloque le commit. Une mesure qui s'améliore met à jour `reference.json` dans le même commit.
- **Refonte** : suivre [docs/10-plan-refonte.md](docs/10-plan-refonte.md) phase par phase. Ne jamais mélanger « déplacer du code » et « changer son comportement » dans le même commit.
- **Pas de sur-réglage** : un seuil se règle sur les extraits de référence et se valide sur des extraits jamais utilisés pour le régler.

- Les vidéos vont dans `data/` (`data/raw/` pour les sources, `data/output/` pour les clips). Ne jamais les versionner : elles sont lourdes et soumises à licence.
- **Ne jamais demander ni afficher de token** (Hugging Face, Kaggle, Anthropic). L'utilisateur se connecte lui-même avec `hf auth login` ou un fichier de token Kaggle.
- **Ne pas accepter d'accord de licence ou de NDA à la place de l'utilisateur.** Pour SoccerNet, c'est lui qui accepte le NDA sur Hugging Face.
- SoccerNet est limité à la **recherche** par son NDA. Ses vidéos ne doivent jamais servir dans le produit commercial.
- Avant de lancer un traitement long ou coûteux (appels à l'API Claude sur beaucoup de clips), annoncer le coût estimé.
