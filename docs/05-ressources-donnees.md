# Ressources : vidéos de test

Tous ces jeux de données contiennent des **fichiers vidéo**, pas seulement du code. Ils sont réservés aux **tests et au développement**. Vérifier la licence de chacun avant tout usage commercial.

## Caméra tactique

### SoccerTrack (Université de Tsukuba, workshop CVSports de CVPR 2022)
- Caméra **fisheye grand angle** fixe sur tout le terrain, plus des vidéos **drone** vues du dessus.
- Annotations : boîtes autour des joueurs, identifiant et équipe, ce qui permet de mesurer la qualité du suivi.
- Séquences courtes, idéales pour un premier test. C'est le plus proche d'une caméra de type Veo.
- Téléchargement : [kaggle.com/datasets/atomscott/soccertrack](https://www.kaggle.com/datasets/atomscott/soccertrack). Il faut un compte Kaggle, puis le bouton **Download** ou l'API Kaggle avec un token.
- Code : [github.com/AtomScott/SoccerTrack](https://github.com/AtomScott/SoccerTrack).
- Licence du dataset : non indiquée sur la page GitHub, à vérifier sur Kaggle.

### SoccerTrack v2 (2025, mêmes auteurs) : **utilisé, sur Hugging Face**
- 10 matchs universitaires filmés par une **caméra panoramique fixe** qui couvre tout le terrain, à 25 fps et en 4K (la plupart des clips font 4096×1080).
- **Licence CC BY 4.0** : partage et adaptation autorisés, y compris pour un usage commercial, **à condition de citer les auteurs** (article [arXiv:2508.01802](https://arxiv.org/abs/2508.01802)). À confirmer dans [LICENSE-DATA](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA) avant tout usage dans le produit.
- Dépôt officiel : [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2). Il est **gated** (validation automatique) et contient :
  - les mi-temps complètes de 45 minutes, environ 3,3 Go chacune ;
  - les annotations d'état du jeu (`gsr/`, environ 2,7 Go de JSON par mi-temps, avec numéros, rôles et équipes) ;
  - les annotations d'actions avec le ballon reliées aux joueurs (`bas/`), très utiles pour valider notre détection d'actions ;
  - un clip de 4 minutes par match (`mot/clips/`).
- Miroir **non gated** : [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2). Il contient les mêmes clips de 4 minutes, octet pour octet, avec les boîtes de suivi en Parquet.
- **Téléchargé** dans `data/raw/soccertrack_v2/` : le clip `117093` et les annotations. Commande utilisée :
  ```
  .venv/bin/hf download trackbench/soccertrack_v2 videos/117093.mp4 --repo-type dataset --local-dir data/raw/soccertrack_v2
  ```
- **Téléchargé depuis le dépôt officiel** dans `data/raw/soccertrack_v2_officiel/`, après acceptation des conditions par l'utilisateur et `hf auth login`. Il s'agit des actions, du ballon et de la calibration du match 117093. Les fichiers lourds (`gsr/`, mi-temps complètes, `tracker_box_data.xml`) n'ont pas été téléchargés. Commande utilisée :
  ```
  .venv/bin/hf download atomscott/soccertrack-v2 bas/117093/117093_12_class_events.json ball/117093_1st_ball.npz ball/117093_2nd_ball.npz raw/117093/117093_keypoints.json raw/117093/117093_homography.npy raw/117093/117093_padding_info.csv raw/117093/117093_camera_intrinsics.npz mot/README.md README.md --repo-type dataset --local-dir data/raw/soccertrack_v2_officiel
  ```
  Avec `hf download`, quand on donne des noms de fichiers, l'option `--include` est ignorée : il faut lister les fichiers directement.

### TeamTrack (2024, mêmes auteurs)
- Version étendue de SoccerTrack : football, basket et handball, terrain entier.
- [atomscott.github.io/TeamTrack](https://atomscott.github.io/TeamTrack), article [arXiv:2404.13868](https://arxiv.org/abs/2404.13868).

### Alfheim (Université d'Oslo et Simula, stade de Tromsø en Norvège)
- 3 caméras fixes plus une **vue panoramique** de tout le terrain, sur des **matchs complets**.
- Positions réelles des joueurs mesurées par capteurs, ce qui fournit une référence pour évaluer le suivi.
- [datasets.simula.no/alfheim](https://datasets.simula.no/alfheim/). Site non vérifié par Claude (erreur de certificat avec son outil de lecture web) : l'ouvrir dans un navigateur.

## Plan large proche de la TV

### DFL Bundesliga Data Shootout (Kaggle, 2022)
- Matchs de Bundesliga en plan large qui suit le jeu, sans changements de plan ni ralentis.
- Bon intermédiaire entre la caméra tactique et la TV. Les démos football de Roboflow utilisent des extraits de ce type.
- [kaggle.com/competitions/dfl-bundesliga-data-shootout/data](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/data) : accepter le règlement de la compétition, puis **Download All**.
- Détails (nombre de vidéos, durée, taille) non vérifiés : la page Kaggle n'est pas lisible sans navigateur.

## TV

### SoccerNet (550 matchs)
- 500 + 50 matchs TV de 6 championnats européens, en `.mkv` à 25 images par seconde, en 720p ou 224p.
- Sous-ensembles utiles :
  - **Tracking** : suivi des joueurs, des arbitres et du ballon sur les extraits de la caméra principale ;
  - **Jersey Number** : numéros de maillot, pour entraîner l'OCR ;
  - **Re-Identification** : correspondance des joueurs entre images d'action et ralentis ;
  - **Game State Reconstruction** : position, équipe et numéro de chaque joueur.
- Accès : [soccer-net.org/data](https://www.soccer-net.org/data). Données hébergées sur Hugging Face.
  1. Créer un compte Hugging Face. **Fait** par l'utilisateur.
  2. Accepter le **NDA SoccerNet** sur la page du dataset Hugging Face. C'est à l'utilisateur de le faire.
  3. `.venv/bin/hf auth login`, lancé **par l'utilisateur**, avec un token en lecture.
  4. Télécharger avec le paquet `SoccerNet` (déjà installé dans le `.venv`), qui télécharge depuis Hugging Face par défaut.
- **Attention** : le NDA limite l'usage à la recherche. Jamais dans le produit commercial.

## Images annotées (pour entraîner la détection)

Roboflow Universe :
- joueurs : [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)
- ballon : [football-ball-detection](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg)
- points clés du terrain : [football-field-detection](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)

## Nos propres vidéos (recommandé à terme)

Filmer un match d'une académie locale avec un téléphone sur un trépied en hauteur, au milieu du terrain, **avec l'accord du club et des parents**. C'est le type de vidéo des futurs clients, et nous en sommes propriétaires : c'est la seule source utilisable pour améliorer les modèles du produit.

## YouTube

Beaucoup de clubs publient des matchs complets filmés avec une caméra Veo ou Pixellot (recherches possibles : « Veo full match », « full match tactical camera »). Ces vidéos appartiennent aux clubs, et les règles de YouTube interdisent de les télécharger sans autorisation : demander l'accord du club.

## Ordre conseillé

1. SoccerTrack, pour un test rapide.
2. Alfheim, pour un match complet.
3. DFL, puis SoccerNet, pour le passage à la TV.
4. Nos propres vidéos.

## Images de ballon annotées : candidats pour affiner le détecteur (7 décembre 2026)

Besoin (S5) : des boîtes de ballon sur des images de caméra tactique, pour affiner RF-DETR (le ballon fait environ 10 px de haut dans nos panoramas). Rien n'est téléchargé ni utilisé à ce jour ; chaque licence est à confirmer avant usage (règle de [09-licences.md](09-licences.md)).

| Jeu | Contenu | Licence annoncée | Verdict |
|---|---|---|---|
| **TeamTrack** (Kaggle `atomscott/teamtrack`, mêmes auteurs que SoccerTrack v2) | Football en vue latérale fisheye 8K (`soccer_side`, 30 min) et en vue de drone (`soccer_top`, 30 min) : 1 242 000 boîtes par vue, soit exactement **23 par image** à 30 i/s (22 joueurs + **vraisemblablement le ballon**), clips MOT de 30 s (`gt.txt` d'environ 0,56 Mo, vidéo d'environ 14 Mo) | **MIT** (fiche Kaggle). Le site du jeu est en CC BY-SA 4.0 : à ne pas confondre avec les données | ✅ Meilleur candidat : même type de caméra (fixe, plein terrain), licence permissive. **Vérifié le 7 déc. 2026** sur un clip : la piste 22 est le ballon (boîtes de 9 × 8 à 21 × 17 px dans une image de 6 500 × 1 000, la taille de nos ballons), annoté sur les 750 images, y compris quand il est caché derrière un joueur (la boîte est alors une estimation). **Reste** : la licence réelle des données (MIT sur Kaggle, CC BY-SA 4.0 sur le site) |
| **SoccerTrack v1** (Kaggle `atomscott/soccertrack`, 6,8 Go) | Mêmes caméras (fisheye 8K et drone 4K), « Ball tracking ✅, Bounding box ✅ », 82 800 images et 2 484 000 boîtes | **LGPL 3.0** (fiche Kaggle) : licence de logiciel appliquée à des données, effet sur un modèle affiné incertain | ⚠️ Revue juridique avant tout usage |
| Jeux « football ball » de Roboflow Universe | Images variées, souvent de télévision ; plusieurs en CC BY 4.0 ou domaine public, descriptions vides | À lire sur chaque page | ⚠️ Domaine différent (ballon plus gros), complément seulement |
| SoccerNet (dont la copie Voxel51 « MIT ») | Ballon annoté | NDA de recherche | ❌ Interdit dans le produit (règle de CLAUDE.md) ; la mention MIT de la copie ne change pas le NDA d'origine |
| Open Soccer Ball Dataset (IEEE DataPort) | Ballon vu par un robot humanoïde | Connexion IEEE | ❌ Domaine sans rapport |

Sources : fiches Kaggle [TeamTrack](https://www.kaggle.com/datasets/atomscott/teamtrack) et [SoccerTrack](https://www.kaggle.com/datasets/atomscott/soccertrack), page du jeu [TeamTrack](https://atomscott.github.io/TeamTrack).
