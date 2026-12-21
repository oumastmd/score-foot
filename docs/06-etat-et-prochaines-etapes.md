# État du projet et prochaines étapes

Dernière mise à jour : 21 décembre 2026.

## Fait

- [x] Étude de faisabilité : idée, architecture, coûts, concurrence, juridique (voir les autres fichiers de `docs/`).
- [x] Environnement Python `.venv/` (Python 3.9.6) avec `huggingface_hub` 1.8.0 et `SoccerNet`.
- [x] Compte Hugging Face créé par l'utilisateur.
- [x] **Première vidéo de test téléchargée** : clip `117093` de SoccerTrack v2, dans `data/raw/soccertrack_v2/` (voir [05-ressources-donnees.md](05-ressources-donnees.md)).
  - `videos/117093.mp4` : 291 Mo, 4 minutes (5 976 images à 25 fps), 4096×1080, caméra panoramique fixe sur tout le terrain, split « validation ».
  - `annotations/boxes.parquet` : boîtes de référence (22 joueurs sur chaque image, identifiants de suivi) pour les 10 clips. Utile pour l'étape 7 (mesure de la précision).
  - `sequences.parquet` : fps, nombre d'images et résolution de chaque clip.
- [x] **Fichiers du dépôt officiel** `atomscott/soccertrack-v2` pour le match 117093, dans `data/raw/soccertrack_v2_officiel/` : actions avec le ballon (`bas/`), trajectoire du ballon (`ball/`), calibration du terrain (`raw/117093/` : points clés, homographie, décalage des mi-temps).
- [x] Dépendances de vision installées ([pyproject.toml](../pyproject.toml)), ffmpeg via `imageio-ffmpeg`.
- [x] Analyse de la vidéo, test YOLO et prototype de suivi sur 30 s : voir [07-analyse-video-test.md](07-analyse-video-test.md).
- [x] Code et documentation versionnés avec git et poussés sur GitHub : `https://github.com/oumastmd/score-foot` (branche `main`). Les vidéos, les poids des modèles et le `.venv` ne sont pas versionnés.

## En attente de l'utilisateur

Claude ne peut pas faire ces étapes à sa place :

- [ ] **Accepter le NDA SoccerNet** sur la page du dataset Hugging Face (lien depuis [soccer-net.org/data](https://www.soccer-net.org/data)).
- [x] Connexion à Hugging Face en ligne de commande (`hf auth login`) faite par l'utilisateur.
- [ ] *(Facultatif)* **Compte Kaggle et token API**, seulement pour DFL. Ce n'est plus nécessaire pour SoccerTrack, qui est sur Hugging Face.
- [x] Accès au dépôt officiel `atomscott/soccertrack-v2` accepté par l'utilisateur.
- [ ] **Jeton GitHub en lecture seule et secret Kaggle `GITHUB_TOKEN`**, puis l'attacher aux notebooks `score-foot-donnees` et `score-foot-campagne-gpu` : procédure dans [13-kaggle.md](13-kaggle.md).

## Prochaines étapes techniques

Les fonctionnalités de la version 1, leur état et l'ordre de travail sont dans [00-version-1.md](00-version-1.md). La liste ci-dessous garde l'historique des étapes.

1. [x] Installer ffmpeg et les dépendances de vision : `imageio-ffmpeg` (ffmpeg 7.1), `ultralytics`, `supervision`, `torch` avec MPS, `opencv-python`, `pandas` et `pyarrow`. Versions dans [pyproject.toml](../pyproject.toml).
2. [x] Télécharger une première vidéo dans `data/raw/` : fait, clip SoccerTrack v2 `117093`.
3. [x] Prototype de détection et de suivi sur 30 s ([scorefoot/etapes/suivi.py](../src/scorefoot/etapes/suivi.py)) : 98,3 % des joueurs détectés, 2,2 personnes en trop par image, 89,7 % de rappel d'identité, 20 changements d'identifiant (marge de 6 m). Détails dans [07-analyse-video-test.md](07-analyse-video-test.md). Vidéo : `data/output/prototype_117093/suivi.mp4`.
4. Équipes par la couleur des maillots, puis correction du suivi :
   - [x] **Classement des trajectoires** ([scorefoot/equipes/classement.py](../src/scorefoot/equipes/classement.py)) : équipe A, équipe B, gardiens, arbitre, arbitres assistants. Sur 30 s, les 33 trajectoires sont bien classées (vérification visuelle) et on compte 10 joueurs de champ + 1 gardien par équipe sur une image type. Détails dans [07-analyse-video-test.md](07-analyse-video-test.md).
   - [x] **Correction du suivi par la couleur** ([scorefoot/suivi/correction.py](../src/scorefoot/suivi/correction.py)) : découpe aux échanges entre adversaires, recollage des morceaux, retrait des arbitres. Sur 30 s : rappel d'identité de 90,1 % à **98,6 %**, IDF1 de 0,86 à **0,99**, 33 trajectoires réduites à **22, une par joueur**. Détails dans [07-analyse-video-test.md](07-analyse-video-test.md).
   - [ ] Valider les seuils (équipes et découpe) sur d'autres clips de SoccerTrack v2, puis sur un match complet.
5. [ ] Détection de la possession et découpe des actions, puis montage ffmpeg d'une vidéo par identifiant de suivi.
6. [ ] OCR des numéros et Re-ID pour passer de « identifiant de suivi » à « joueur réel ».
7. [ ] Mesure de la précision avec les annotations de SoccerTrack.
8. [ ] Cascade de vérification avec Claude Haiku 5.5 puis Claude Opus 5.5, en JSON structuré et via l'API Batch.
9. [ ] Plus tard : version SaaS (upload, file de tâches, suppression automatique, CGU, CNDP).

## Journal

| Date | Étape |
|---|---|
| 2026-12-21 | Dépôt rendu public. Phases 4.5 à 4.13 (voir [10](10-plan-refonte.md)) : essais d'identité écartés (mouvement, Re-ID), module A (alignement des actions, montage recadré, correspondance, critère A 79,2 %), ballon (générique, suivi temporel, affinage TeamTrack : non résolu). Documentation de la recherche : [14](14-recherche-et-resultats.md) |
| 2026-12-05 | Phase 4.1 à 4.4 : diagnostic des équipes, positions lissées (distance 154 % → 101 %), classement corrigé (arbitre central unique, gardiens sur le terrain, couleur par image) ; IDF1 moyen 0,870 → 0,911 sur les 5 extraits de référence, validé sans dégradation sur 4 extraits jamais vus (118576, 128058). Reste : IDF1 ≥ 0,90 partout, qui demande la Re-ID |
| 2026-12-05 | Comparaison complète sur Kaggle (7,9 h de GPU) : RF-DETR Medium reste le meilleur détecteur Apache 2.0 (rappel 0,991, 0,26 s/image) ; D-FINE et RT-DETRv2 écartés ; tracker à choisir en phase 4 (OC-SORT, ByteTrack et C-BIoU proches). Détail dans `docs/07` |
| 2026-12-05 | Kaggle : un notebook lancé par `kaggle kernels push` ne lit pas les secrets ; le lanceur passe désormais par le MCP Kaggle (`save_notebook`), secret `GITHUB_TOKEN` vérifié. Jeton GitHub corrigé (accès à `score-foot`). MCP GitHub en lecture seule installé et vérifié. Notebook `score-foot-donnees` réussi (exécution 13) : dépôt privé cloné, 4 vidéos et annotations téléchargées et vérifiées, 0 erreur. **À reprendre** : commiter le lanceur MCP, lancer `scorefoot campagne --ou kaggle --rapide`, attacher le secret au notebook `score-foot-campagne-gpu`, récupérer la campagne v1 (`score-foot-campagne-gpu`) et analyser la comparaison D-FINE / RF-DETR / RT-DETRv2 |
| 2026-12-05 | Campagnes unifiées (`scorefoot campagne`, module `scorefoot.campagne`) : mêmes étapes et même exécuteur en local et sur Kaggle. Intégration GitHub ↔ Kaggle : modèles de notebook dans `kaggle/`, clone du dépôt privé au commit exact via le secret `GITHUB_TOKEN`, données publiques téléchargées une fois par le notebook `score-foot-donnees`. Anciens scripts `scripts/kaggle/` retirés. Procédure : `docs/13-kaggle.md` |
| 2026-12-03 | Étude de faisabilité, création du dossier, de l'environnement Python et de la documentation |
| 2026-12-03 | MCP Hugging Face connecté. Téléchargement du clip SoccerTrack v2 `117093` et des annotations de suivi |
| 2026-12-03 | Installation des dépendances de vision et de ffmpeg (`imageio-ffmpeg`). GPU MPS et lecture de la vidéo vérifiés |
| 2026-12-03 | Analyse de la vidéo de test et premier test YOLO : voir [07-analyse-video-test.md](07-analyse-video-test.md) |
| 2026-12-03 | `hf auth login` fait. Petits fichiers du dépôt officiel dans `data/raw/soccertrack_v2_officiel/` (actions, ballon, calibration). Prototype de suivi sur 30 s |
| 2026-12-03 | Correction : marge du filtre grossier portée de 2 à 6 m (un joueur parti chercher le ballon pour une touche changeait d'identifiant). Vidéo de 30 s refaite |
| 2026-12-04 | Mise à jour de la documentation, ajout d'un README, premier commit git et push sur GitHub |
| 2026-12-04 | Nouveau Mac : clone du dépôt, `.venv` recréé avec le Python 3.9.6 du système (`/usr/bin/python3` ; le `python3` par défaut est en 3.14, incompatible avec torch 2.8). Prototype de suivi relancé : mêmes résultats |
| 2026-12-04 | Équipes par la couleur des maillots (`scripts/equipes.py`) : 33 trajectoires sur 33 bien classées sur 30 s |
| 2026-12-04 | Correction du suivi par la couleur (`scripts/correction_suivi.py`) : rappel d'identité 98,6 %, 22 trajectoires pour 22 joueurs sur 30 s |
| 2026-12-04 | Validation sur 5 extraits (`scripts/valider.py`) : le classement par équipe échoue sur 118575 et 128057. Écart typique minimal de teinte relevé à 4, seuil à 3,2, nouvelle règle pour les gardiens |
| 2026-12-04 | Phase 0 de la refonte : téléchargement vérifié des données de test, cache des détections (résultats identiques), test de non-régression sur 5 extraits avec référence figée |
| 2026-12-04 | Phase 1 de la refonte : paquet `scorefoot` en Python 3.12, configuration TOML, contrats de données, `manifest.json`, commande unique. Résultats identiques à l'octet près, détection comprise |
| 2026-12-04 | Phase 2 de la refonte : 41 tests unitaires, 5 tests d'intégration sur vidéo synthétique, non-régression dans pytest, contrôle par sabotage. Une fragilité du classement trouvée et enregistrée (`xfail`, phase 4) |
| 2026-12-04 | Phase 3 (en cours) : RF-DETR Medium (Apache 2.0) intégré en tuiles et float16. Équivalent à YOLO en moyenne sur le pipeline complet, mais critère non atteint sur 118575 : YOLO reste par défaut. Vidéo de contrôle des changements d'identifiant |
| 2026-12-04 | Trackers : `trackers` 2.6.0 intégré, 12 combinaisons comparées. RF-DETR + C-BIoU : rappel au niveau partout, IDF1 corrigé moyen égal à la référence (0,871), effectifs meilleurs, mais identité en recul sur 117093 |
| 2026-12-04 | Passage à numpy 2 (scipy 1.13.1 → 1.16.3, puis numpy 1.26.4 → 2.3.5), chacun vérifié par les tests et la non-régression : mesures identiques |
| 2026-12-04 | Kaggle connecté (MCP et outil `kaggle`, 30 h de GPU par semaine). Premier notebook GPU (Tesla T4) : banc des détecteurs, résultats identiques au Mac, RF-DETR float16 27 % plus rapide qu'en local |
| 2026-12-04 | Le projet couvre deux modules : clips par joueur et analyse tactique. Fonctionnalités de la version 1 dans `docs/00-version-1.md`. Coûts et juridique rangés dans `docs/plus-tard/` (version SaaS) |
