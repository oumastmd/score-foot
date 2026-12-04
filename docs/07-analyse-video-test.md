# Analyse de la vidéo de test (SoccerTrack v2, clip 117093)

Analyse du 3 décembre 2026. Images et résultats dans `data/output/analyse_117093/`. Script : [scripts/test_detection.py](../scripts/test_detection.py).

## Ce que montre la vidéo

- Panorama assemblé à partir de plusieurs caméras fixes, en 4096×1080 à 25 fps. Tout le terrain est visible en permanence.
- Forte déformation sur les bords, et une perspective marquée : un joueur mesure environ 34 px de haut au fond du terrain et 90 à 110 px près de la caméra. La hauteur médiane est de 46 px.
- Les maillots sont faciles à distinguer : bleu clair pour une équipe, blanc pour l'autre. Les gardiens sont en jaune et en rouge, l'arbitre en noir.
- Les numéros sont lisibles à mi-distance quand le joueur est de dos (on lit par exemple « 39 » ou « 36 »), mais illisibles au fond du terrain.
- Il y a beaucoup de « bruit », typique des vidéos amateurs : public derrière la ligne de touche du fond, remplaçants et staff au bord du terrain, ballons de réserve posés hors du terrain, plots.
- Les annotations du clip contiennent les 22 joueurs sur chacune des 5 976 images, avec un identifiant de suivi stable. Elles ne contiennent pas l'arbitre, le ballon, l'équipe ni le numéro : ces informations sont dans le dépôt officiel (gated).

## Test de détection YOLO (modèle COCO standard, image 3000)

| Réglage | Joueurs trouvés (IoU ≥ 0,5) | Personnes détectées | Temps (MPS) |
|---|---|---|---|
| yolo11m, image réduite à 640 px | 3 / 22 | 9 | 0,10 s |
| yolo11m, 1920 px | 21 / 22 | 29 | 0,16 s |
| yolo11m, pleine résolution 4096 px | 21 / 22 (22 à IoU 0,3) | 42 | 0,22 s |
| yolo11m, tuiles de 1280 px | 21 / 22 (22 à IoU 0,3) | 43 | 0,39 s |

Conclusions :
1. **Il faut travailler en pleine résolution.** À 640 px, les joueurs ne mesurent plus que 7 px et le détecteur les rate.
2. Le modèle standard trouve déjà **tous les joueurs**, mais aussi **une vingtaine de personnes en trop** (public, staff, arbitre). Il faut donc filtrer avec un **masque du terrain**.
3. **Le ballon est le point difficile.** Les 3 ballons détectés sont des ballons de réserve hors du terrain, et le ballon du match n'a pas été trouvé sur cette image. Il faudra un détecteur de ballon entraîné sur du football, plus un suivi du ballon dans le temps (interpolation quand il disparaît).
4. Temps de calcul : environ 0,2 s par image sur le Mac. Cela fait environ 20 minutes pour ce clip de 4 minutes, et environ 8 heures pour un match complet de 90 minutes si on traite toutes les images. C'est suffisant pour le prototype ; la production demandera un GPU cloud, ou un traitement d'une image sur deux.

## Plan d'analyse retenu pour ce type de vidéo

1. **Masque du terrain, défini une seule fois par vidéo** puisque la caméra est fixe : détection automatique de la pelouse (vert et lignes), ou 4 coins cliqués par l'utilisateur à l'upload. On ne garde que les personnes dont les pieds sont sur le terrain.
2. **Détection des joueurs** en pleine résolution avec YOLO, puis **suivi ByteTrack** (`supervision`). Évaluation par rapport aux 22 trajectoires annotées.
3. **Équipes** : K-means sur la couleur du haut du maillot, en retirant les pixels verts. On obtient 2 équipes, plus les gardiens et l'arbitre comme cas à part.
4. **Ballon** : détecteur spécialisé (dataset Roboflow `football-ball-detection`) sur des tuiles en pleine résolution, limité au masque du terrain, avec suivi et interpolation.
5. **Coordonnées terrain** : passer des pixels aux mètres (homographie à partir des lignes du terrain). C'est nécessaire parce qu'au fond, 1 px représente beaucoup plus de distance qu'au premier plan. La possession et les règles de vitesse se calculent en mètres. Le panorama étant assemblé, une seule homographie risque de ne pas suffire.
6. **Possession puis actions** : le joueur le plus proche du ballon, en mètres, pendant un minimum d'images. On découpe ensuite avec la marge avant et après.
7. **Numéros** : OCR seulement quand le joueur est assez grand (plus de 70 px environ) et de dos, avec un vote sur plusieurs images.

## Calibration du terrain (fichier `raw/117093/117093_keypoints.json`)

- 65 points du terrain (coins, surfaces, rond central, lignes) avec leurs coordonnées en mètres sur un terrain de 105 × 68 m, l'origine étant le coin au fond à gauche. Les pixels sont **dans le même repère que le clip de 4 minutes** : vérifié en dessinant les points sur une image (`data/output/analyse_117093/calibration.jpg`).
- Conversion pixels → mètres par interpolation « thin plate spline », parce qu'une seule homographie ne colle pas au panorama assemblé.
- **Limite importante** : au fond du terrain, la profondeur est très écrasée, avec environ 26 pixels pour 14 m, soit 1 pixel ≈ 0,5 m. La position en profondeur des joueurs du fond est donc précise à 1 ou 2 m près seulement. Il faudra en tenir compte pour la possession.
- Dans le produit, on n'aura pas ce fichier. Il faudra soit faire cliquer quelques points du terrain par l'utilisateur à l'upload, soit détecter automatiquement les points clés (dataset Roboflow `football-field-detection`).
- Le fichier `camera_intrinsics.npz` contient des objets Python sérialisés (pickle) : ne pas l'ouvrir avec `allow_pickle=True`. On n'en a pas besoin.

## Prototype de suivi ([scripts/prototype_suivi.py](../scripts/prototype_suivi.py))

1. Détection YOLO (yolo11m, COCO) en pleine résolution (`imgsz=4096`), seuil de confiance 0,1.
2. Filtre grossier : pieds à moins de 6 m des lignes. Avec 2 m, un joueur parti chercher le ballon pour une touche (jusqu'à 5,4 m dehors) disparaissait plus de 2 s et revenait avec un nouvel identifiant ; corrigé le 3 décembre 2026.
3. Suivi ByteTrack (`supervision`), avec 2 secondes de mémoire quand un joueur est perdu.
4. **Filtre des trajectoires** : on garde une trajectoire si elle dure au moins 1 s et reste au moins 60 % du temps sur le terrain (marge de 0,5 m). Le banc et le staff restent dehors, alors qu'un joueur ne sort que brièvement.
5. Deuxième passe : vidéo annotée (`suivi.mp4`), avec les trajectoires gardées en couleur et les écartées en gris. Trajectoires (pixels et mètres) dans `trajectoires.parquet`, mesures dans `resume.json`.

Essai sur 4 s : les personnes en trop passent de 12,9 à 1,5 par image grâce au filtre des trajectoires, sans perdre de joueur. Celles qui restent sont surtout l'arbitre, qui sera écarté par la couleur.

### Résultats sur 30 s (750 images, `data/output/prototype_117093/`)

Version actuelle (marge de 6 m), après le filtre des trajectoires. Entre parenthèses, la première version avec une marge de 2 m :

| Mesure (IoU ≥ 0,5) | Résultat |
|---|---|
| Joueurs détectés (rappel) | 98,3 % (97,9 %) |
| Personnes en trop par image | **2,2** (2,2), surtout l'arbitre et l'arbitre assistant. Il y en avait 19 avant le filtre des trajectoires |
| Rappel d'identité (IDR : part du temps où chaque joueur garde son identifiant principal) | 89,7 % (88,5 %) |
| Changements d'identifiant (22 joueurs, 30 s) | 20 (21) |
| Identifiants par joueur (moyenne / max) | 1,6 / 5 (1,7 / 5) |

Temps : 0,15 à 0,25 s par image, presque tout pour YOLO. 30 s de vidéo prennent 2 à 3 minutes sur le Mac.

**Le point faible est l'identité, pas la détection.** Analyse des 21 changements d'identifiant de la première version (marge de 2 m). Celui du joueur parti chercher le ballon pour une touche a depuis été corrigé :
- 15 sur 21 se produisent **au fond du terrain**, où les joueurs sont petits et se superposent ;
- 8 sont des **échanges** quand deux joueurs se croisent. Un joueur a même échangé un instant avec l'arbitre. Plusieurs ne durent que 1 à 6 images avant de revenir ;
- 7 sont des **pertes** : le joueur est perdu, puis repris avec un nouvel identifiant ;
- 6 sont des retours à l'identifiant d'origine juste après un échange bref.

Corrections prévues, de la plus simple à la plus lourde :
1. **Couleur d'équipe** : on interdit les échanges entre équipes adverses et avec l'arbitre, qu'on écarte au passage.
2. **Recollage des morceaux de trajectoire** : la vidéo est traitée après coup, donc on peut relier une trajectoire qui s'arrête à une autre qui commence juste après, au même endroit et avec la même couleur.
3. **Lissage** des échanges de quelques images.
4. **Re-ID et numéro** pour les échanges entre coéquipiers.
5. À tester aussi : un tracker qui utilise l'apparence (BoT-SORT avec Re-ID).

## Données du dépôt officiel (accès accepté)

Ces annotations ne servent pas au produit, qui ne reçoit que la vidéo du client. Elles servent de **corrigé** : on fait tourner notre pipeline sur la vidéo, puis on compare automatiquement avec ces données pour mesurer la précision de chaque étape. Cela remplace l'annotation manuelle de matchs de référence prévue dans [02-architecture-technique.md](02-architecture-technique.md).

- `bas/` : toutes les actions avec le ballon (12 classes : `PASS`, `HIGH PASS`, `DRIVE`, `THROW IN`, `OUT`, etc.), avec l'image, l'équipe et l'identifiant du joueur. Exemple : `{"label": "PASS", "frame": 17, "team": "right", "player_id": "467351"}`. C'est **exactement la sortie attendue de notre produit**, donc la mesure directe de la justesse des clips.
- `gsr/` : sur chaque image, l'équipe, le numéro, le rôle et la position en mètres de chaque joueur. Sert à vérifier les équipes, l'OCR des numéros et la Re-ID.
- `ball/` : la trajectoire du ballon. **Attention** : elle est reconstruite par interpolation en ligne droite entre les actions annotées, et ne mesure pas le ballon sur chaque image. Elle reste approximative pour évaluer un détecteur de ballon.
- `raw/` : la calibration de chaque match (65 points clés du terrain, cartes de déformation). Sert à passer des pixels aux mètres pendant l'évaluation.
- Licence CC BY 4.0 : on peut aussi s'en servir pour affiner nos modèles, contrairement à SoccerNet.
- À résoudre : retrouver la position du clip de 4 minutes (`mot/clips`) dans la mi-temps, pour aligner les actions de `bas/` sur les images du clip.

## Pourquoi on garde cette résolution

4096×1080 est une bonne résolution : avec YOLO en pleine résolution, les 22 joueurs sont trouvés. Le problème venait de la réduction à 640 px faite par défaut, pas de la vidéo. Les joueurs paraissent petits parce que la caméra filme tout le terrain : c'est le principe d'une caméra tactique, et ce sera aussi le cas des vidéos des clients (Veo en 4K panoramique, téléphone sur trépied en 1080p, souvent moins bien). Développer sur une vidéo plus facile donnerait un système qui marche en test et échoue chez les clients. Plus tard, il faudra au contraire tester sur une vidéo de moins bonne qualité, par exemple un téléphone en 1080p.
