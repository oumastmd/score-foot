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

## Prototype de suivi ([scorefoot/etapes/suivi.py](../src/scorefoot/etapes/suivi.py))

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

## Équipes par la couleur des maillots ([scorefoot/equipes/classement.py](../src/scorefoot/equipes/classement.py))

Analyse du 4 décembre 2026, sur les 33 trajectoires gardées par le prototype de suivi (30 s). Sorties dans `data/output/prototype_117093/` : `equipes.parquet`, `equipes_planche.jpg` (une vignette par trajectoire, rangées par classe), `equipes.mp4` et `equipes_apercu.jpg`, `resume_equipes.json`.

### Méthode

1. **Couleur d'une détection** : bande entre 15 % et 50 % de la hauteur de la boîte, au centre de la largeur, sans les pixels de pelouse (teinte verte). On prend la couleur médiane en Lab, une image sur 5.
2. **Couleur d'une trajectoire** : médiane de ses détections.
3. **Premier tri** : K-means à 2 groupes (écrit avec numpy, sans scikit-learn), pondéré par la durée des trajectoires. La luminosité L compte 0,35 fois moins que la teinte (a, b). Au-delà d'une distance de 23, une trajectoire n'est dans aucune équipe.
4. **Affinage** : distance mesurée en « écarts typiques » de chaque équipe, canal par canal (médiane et écart absolu médian). Au-delà de 3,5 écarts typiques, la trajectoire est un gardien ou un arbitre.
5. **Gardien ou arbitre** : une trajectoire hors équipe près d'un but (moins de 20 m de la ligne, hors des couloirs) est un gardien, rattaché à l'équipe qui défend ce but. L'équipe A est celle dont les joueurs sont en moyenne le plus à gauche. Sinon, c'est un arbitre, ou un arbitre assistant s'il reste à moins de 6 m d'une ligne de touche.

### Résultats (30 s)

| Classe | Trajectoires | Présents sur une image type |
|---|---|---|
| Équipe A, joueurs (bleu) | 15 | 10 |
| Équipe A, gardien (jaune) | 1 | 1 |
| Équipe B, joueurs (blanc) | 11 | 10 |
| Équipe B, gardien (rouge) | 1 | 1 |
| Arbitre (noir) | 1 | 1 |
| Arbitres assistants | 4 | 1 |

- **33 trajectoires sur 33 bien classées**, d'après la planche de vignettes. Les annotations du clip ne contiennent pas les équipes (elles sont dans `gsr/`, 2,7 Go par mi-temps, non téléchargé) : la vérification est visuelle.
- Trois des quatre « arbitres assistants » sont des silhouettes floues et sombres le long de la touche du fond, très déformées par le bord du panorama. C'est probablement le second arbitre assistant.
- Temps : environ 7 s pour 30 s de vidéo, sans la vidéo annotée.

### Ce qui a été corrigé en route

1. **Seuil unique en Lab** : 8 joueurs classés « arbitre ». Le blanc varie énormément en luminosité selon l'ombre et le soleil (L de 145 à 245), le bleu beaucoup moins.
2. **Luminosité réduite (× 0,35)** : tous les joueurs en blanc retrouvés, mais l'arbitre assistant en noir et une silhouette floue passaient dans l'équipe bleue.
3. **Distance en écarts typiques par équipe** : chaque équipe tolère sa propre variation. Le premier tri doit rester assez strict pour calculer cette variation sur des joueurs sûrs.

**Limite : le seuil du premier tri est sensible.** Sur ce clip, seules les valeurs de 22 à 24 classent tout correctement : à 21 ou moins, deux joueurs en blanc à l'ombre deviennent « arbitre » ; à 25, l'arbitre assistant passe dans l'équipe bleue. Il faudra valider sur d'autres clips, avec les équipes de `gsr/` comme corrigé.

### La couleur détecte les échanges d'identifiant, mais avec du bruit

Pour chaque joueur de champ, on regarde à chaque image si la couleur correspond à l'équipe de sa trajectoire (« pureté »). La pureté médiane est de 83 %, et les désaccords forment des **blocs continus**. Comparaison avec la vraie identité des annotations :

| Trajectoire | Couleur image par image | Vraie identité (annotations) | Conclusion |
|---|---|---|---|
| 18 (bleu) | bleu, puis blanc sur le dernier tiers | joueur 19, puis joueur 14 | vrai échange, bien détecté |
| 13 (bleu) | blanc au début, puis bleu | joueur 14, puis joueur 4 | vrai échange, bien détecté |
| 45 (blanc) | bleu au début, puis blanc | joueur 4, puis joueur 14 | vrai échange, bien détecté |
| 2, 10, 12 (blanc) | blocs « bleus » par moments | un seul joueur du début à la fin | fausses alertes : blanc à l'ombre |

La couleur est donc **fiable par trajectoire** et **utile pour repérer les échanges entre adversaires**, mais trop bruitée image par image pour couper une trajectoire sans précaution. Accord image par image selon la taille du joueur : 77 % sous 45 px de haut, 89 % entre 60 et 80 px.

## Correction du suivi par la couleur ([scorefoot/suivi/correction.py](../src/scorefoot/suivi/correction.py))

### Vraies bascules et fausses alertes

Score de couleur sur chaque image : différence des distances (en écarts typiques) aux deux équipes, positive quand la couleur ressemble à l'équipe de la trajectoire. Lissage par médiane glissante sur 1 s, puis recherche des blocs où le score lissé reste négatif. Comparaison avec la vraie identité des annotations :

| Blocs | Marge moyenne | Vraie identité |
|---|---|---|
| Trajectoires 13, 18, 45 | **4,4 à 4,8** | changement de joueur (vrais échanges) |
| Toutes les autres (2, 3, 4, 10, 12, 15, 19, 30...) | **2,8 au plus** | même joueur (blanc à l'ombre, chevauchements) |

La durée ne sépare pas les deux cas : certaines fausses alertes durent plus de 5 s. **La marge les sépare nettement.** Le seuil retenu est 3,5. La proximité d'un adversaire au moment de la bascule ne sépare pas non plus : la position en profondeur est trop imprécise au fond du terrain.

### Méthode

1. **Découpe** : on coupe une trajectoire de joueur quand le score lissé reste négatif au moins 1 s avec une marge moyenne d'au moins 3,5. Le point de coupe exact est l'image où la somme cumulée du score brut change le mieux de sens, dans une fenêtre de 1 s autour de la bordure du bloc.
2. **Équipe de chaque morceau** : signe du score médian du morceau.
3. **Recollage** : la fin d'un morceau est reliée au début d'un morceau de la même équipe qui commence au plus 3 s après (ou jusqu'à 15 images avant : aux points de bascule, les deux morceaux d'un échange se recouvrent légèrement), à une distance atteignable (3 m + 8 m/s × écart). Affectation optimale par l'algorithme hongrois, avec pour coût la distance plus 0,5 par seconde d'écart. Les images en double sont retirées du morceau précédent.
4. **Arbitres et arbitres assistants retirés**, gardiens gardés tels quels. Identifiants renumérotés de 1 à 22, par équipe puis par ordre d'apparition.

### Résultats sur 30 s (747 images avec des détections)

| Mesure (IoU ≥ 0,5) | Suivi brut | Sans arbitres | Découpe seule | Découpe + recollage |
|---|---|---|---|---|
| Joueurs détectés (rappel) | 98,7 % | 98,7 % | 98,7 % | 98,7 % |
| Personnes en trop par image | 2,20 | 0,03 | 0,03 | **0,03** |
| Rappel d'identité (IDR) | 90,1 % | 90,1 % | 90,2 % | **98,6 %** |
| IDF1 | 0,86 | 0,91 | 0,91 | **0,99** |
| Changements d'identifiant | 20 | 18 | 19 | **12** |
| Identifiants par joueur (moyenne / max) | 1,64 / 5 | 1,59 / 5 | 1,64 / 6 | **1,18 / 2** |
| Trajectoires | 33 | 28 | 31 | **22** |

Les chiffres du suivi brut diffèrent légèrement de ceux du prototype (89,7 %) parce que l'évaluation commence ici à l'image 3, la première avec des détections.

- **Le recollage fait l'essentiel du gain.** La découpe seule ne change presque rien aux mesures, mais elle est indispensable : sans elle, les morceaux d'un même joueur appartiennent à des trajectoires de couleurs différentes et ne peuvent pas être recollés.
- Recollages faits : 9. Ils corrigent les 3 échanges entre adversaires (avant correction, le joueur 14 des annotations était réparti sur 3 morceaux de trajectoire, et le joueur 4 sur 4) et 6 pertes de suivi (un joueur perdu puis repris plus loin avec un nouvel identifiant).
- **Les 12 changements restants sont tous des accrocs de 1 à 3 images** : quand deux joueurs se chevauchent, la boîte est brièvement attribuée à l'autre, puis l'identifiant revient aussitôt. Sur la durée, chaque joueur garde le même identifiant.
- 22 trajectoires finales pour 22 joueurs : 10 joueurs de champ et 1 gardien par équipe, chacune présente sur 705 à 747 images.
- Temps : environ 9 s pour 30 s de vidéo, sans la vidéo annotée.

### Limites

- **Seuils réglés sur un seul clip de 30 s** : marge de découpe (3,5), seuil du premier tri des équipes (23). À valider sur d'autres clips et sur des mi-temps complètes.
- **Les échanges entre coéquipiers** ne sont pas corrigés par la couleur. Sur cet extrait, ils sont rares et brefs. Il faudra l'OCR des numéros ou la Re-ID.
- Sur un match complet, un joueur peut sortir du champ ou être remplacé : le recollage limité à 3 s ne relie pas ces cas.

## Remplacement du détecteur : RF-DETR face à YOLO11 (phase 3, 4 décembre 2026)

YOLO11 (Ultralytics) est sous AGPL-3.0, interdit dans le produit. Candidat : **RF-DETR Medium** (Roboflow, Apache 2.0), pré-entraîné sur COCO. Script de comparaison : [scripts/comparer_detecteurs.py](../scripts/comparer_detecteurs.py).

### Détection seule (50 images, 10 par extrait)

| Configuration | Rappel (IoU ≥ 0,5) | Personnes en plus / image | Temps / image (Mac) |
|---|---|---|---|
| YOLO11m, 4096 px (référence) | 97,6 % | 19 | 0,18 s |
| RF-DETR Medium, image entière (576, 544×2048, 768×2880) | 69 à 72 % | 18 à 32 | 0,05 à 0,43 s |
| RF-DETR Medium, image entière 1088×4096 | mémoire du GPU dépassée | | |
| RF-DETR Medium, tuiles de 1088 px, float32 | 98,8 % | 48 | 0,73 s |
| **RF-DETR Medium, tuiles de 1088 px, float16** | **98,8 %** | 48 | **0,35 s** |
| RF-DETR Large, tuiles de 1088 px | 98,6 à 98,7 % | 48 | 0,41 à 0,80 s |

- En image entière, RF-DETR réduit trop l'image : les joueurs du fond disparaissent. **Les tuiles sont indispensables.**
- Le prédicteur optimisé de RF-DETR est figé à sa résolution d'entraînement : il faut créer le modèle directement en 1088 px. La demi-précision divise le temps par 2,1 sans changer le rappel.
- Le modèle Large n'apporte rien de plus que Medium.
- Dans RF-DETR, la classe « personne » est la 1 (0 dans YOLO).

### Pipeline complet (5 extraits de 30 s)

Première version : la non-régression refuse (27 mesures dégradées). Cause trouvée : un joueur coupé par le bord d'une tuile y est détecté avec une boîte tronquée, en plus de sa boîte entière dans la tuile voisine (recouvrement trop faible pour la suppression des doublons). Correction : retirer, dans chaque tuile, les boîtes qui touchent un bord intérieur (le chevauchement de 128 px est plus large qu'un joueur). Test unitaire : 2 boîtes sans la correction, 1 avec.

| Extrait | Rappel YOLO → RF-DETR | IDF1 brut | IDF1 corrigé | Changements d'ID (corrigé) | Écart des effectifs |
|---|---|---|---|---|---|
| 117093, 0:00 | 98,3 → 98,5 % | 0,863 → **0,869** | 0,974 → 0,885 ❌ | 14 → 33 ❌ | 0 → 4 ❌ |
| 117093, 2:00 | 92,1 → 91,8 % | 0,704 → **0,711** | 0,868 → 0,849 | 53 → **25** | 2 → 4 |
| 118575, 0:00 | 88,6 → **86,4 %** ❌ | 0,696 → 0,678 | 0,773 → 0,756 | 44 → 61 | 8 → **4** |
| 128057, 0:00 | 98,1 → 98,3 % | 0,878 → **0,879** | 0,779 → **0,869** | 7 → 22 | 11 → **4** |
| 132877, 0:00 | 97,9 → 97,7 % | 0,924 → 0,911 | 0,955 → **0,975** | 12 → 14 | 2 → **0** |

(Rappel ici = joueurs retrouvés **après** le suivi et ses filtres, d'où des valeurs différentes du tableau précédent.)

- **IDF1 corrigé moyen : 0,870 (YOLO) contre 0,867 (RF-DETR)** : équivalent en moyenne, mais très différent selon l'extrait.
- **Critère de la phase 3 non atteint** : sur 118575, le rappel après suivi baisse de 2,2 points (le critère tolère 1 point), alors que la détection seule y était meilleure (97,7 % contre 95,9 %). Les détections de RF-DETR y sont donc moins bien gardées par le suivi.
- **Les effectifs par équipe s'améliorent sur 3 extraits** mais se dégradent sur 117093, extrait sur lequel les seuils des équipes avaient été réglés.
- Deux hypothèses testées et **rejetées** : (1) des scores de confiance mal adaptés au suivi : au seuil de 0,25, RF-DETR garde 99,2 % des joueurs (YOLO 99,1 %) et proportionnellement moins de fausses détections ; (2) des boîtes d'une autre forme : écart à la boîte annotée de 1 à 2 % pour les deux détecteurs.

**Décision provisoire** : RF-DETR est disponible (`moteur = "rfdetr"`), mais YOLO reste le détecteur par défaut et la référence de non-régression tant que RF-DETR n'atteint pas le critère sur tous les extraits. Suite : comparer les trackers de `trackers` (ByteTrack, OC-SORT, BoT-SORT) avec **les deux** détecteurs, puis rendre le classement des équipes robuste (phase 4), au lieu de régler ses seuils pour un seul détecteur.

## Comparaison des trackers (phase 3.4, 4 décembre 2026)

Bibliothèque `trackers` 2.6.0 (Apache 2.0) intégrée (réglage `suivi.tracker`). Script : [scripts/comparer_trackers.py](../scripts/comparer_trackers.py). 6 trackers × 2 détecteurs × 5 extraits, à partir des détections en cache.

Deux pièges évités avant la mesure :
- `trackers` renvoie aussi les détections non suivies (identifiant `-1`) : elles sont retirées ;
- son seuil de détection « sûre » vaut 0,6 par défaut : une personne détectée sous 0,6 n'y est jamais suivie. Il est aligné à 0,25 (`suivi.seuil_confiance_haute`).
- Découverte sur le tracker actuel : le ByteTrack de `supervision` ajoute 0,1 en interne au seuil d'activation ; une trajectoire n'y naît qu'à partir d'un score de 0,35 (tests unitaires à l'appui).

Moyennes sur les 5 extraits :

| Détecteur / tracker | Rappel après suivi | IDF1 brut | IDF1 corrigé | Changements d'ID | Écart des effectifs |
|---|---|---|---|---|---|
| YOLO11m / ByteTrack `supervision` (référence) | 95,0 % | 0,813 | 0,870 | 26,0 | 4,6 |
| YOLO11m / OC-SORT | 95,3 % | 0,819 | 0,873 | 22,2 | 4,0 |
| YOLO11m / C-BIoU | 96,4 % | 0,820 | 0,873 | 21,4 | 4,0 |
| YOLO11m / BoT-SORT (sans compensation de caméra) | 95,8 % | 0,811 | 0,866 | 23,8 | 3,8 |
| YOLO11m / ByteTrack `trackers` | 96,3 % | 0,806 | 0,858 | 32,4 | 4,2 |
| YOLO11m / SORT | 96,3 % | 0,755 | 0,830 | 32,4 | 5,8 |
| RF-DETR / ByteTrack `supervision` | 94,5 % | 0,809 | 0,867 | 31,0 | 3,2 |
| RF-DETR / OC-SORT | 96,2 % | 0,814 | 0,866 | 32,2 | 2,8 |
| **RF-DETR / C-BIoU** | **95,9 %** | 0,796 | **0,871** | 26,0 | **2,8** |
| RF-DETR / BoT-SORT | 95,5 % | 0,780 | 0,854 | 25,8 | 4,0 |
| RF-DETR / ByteTrack `trackers` | 95,9 % | 0,794 | 0,808 | 44,2 | 3,8 |
| RF-DETR / SORT | 95,6 % | 0,768 | 0,822 | 37,8 | 2,6 |

**RF-DETR + C-BIoU** est la meilleure combinaison sans licence AGPL :
- **critère de la phase 3 atteint sur le rappel** : au moins égal à la référence sur chacun des 5 extraits (118575 : 90,1 % contre 88,6 %) ;
- IDF1 corrigé moyen équivalent (0,871 contre 0,870) ; effectifs par équipe nettement meilleurs (écart 2,8 contre 4,6) ;
- **mais l'identité recule sur 117093** : IDF1 corrigé 0,868 contre 0,974 à 0:00, 0,843 contre 0,868 à 2:00 ; IDF1 brut plus bas sur 3 extraits. La vidéo de contrôle de 117093 à 0:00 compte 21 changements d'identifiant (10 accrochages brefs, **11 durables**) contre 14 (10 brefs, 4 durables) pour la référence.

Aucune combinaison ne domine sur tous les extraits. Conclusion : la paire RF-DETR + C-BIoU est prête à devenir le pipeline de travail, mais elle n'atteint pas encore la référence sur l'identité dans les groupes serrés de 117093 (phase 4 : lissage, contrôle de vitesse, Re-ID).

## Comparaison complète sur Kaggle : RF-DETR, D-FINE, RT-DETRv2 (5 décembre 2026)

Campagne `data/campagnes/20261205-0137-kaggle-v1/` sur GPU Tesla T4 (7,9 h de GPU). Banc : 50 images (10 par extrait de référence). Pipeline complet : 5 extraits × 6 détecteurs × 3 trackers.

**Banc des détecteurs** (rappel à IoU 0,5 ; « en plus » = détections hors annotations, surtout spectateurs et remplaçants, retirées ensuite par le filtre terrain) :

| Détecteur (tuiles 1088) | Licence | Rappel | En plus / image | s / image (T4) |
|---|---|---|---|---|
| **RF-DETR Medium, float16** | Apache 2.0 | **0,991** | 47 | **0,26** |
| RF-DETR Large, float16 | Apache 2.0 | 0,989 | 47 | 0,25 |
| D-FINE X (COCO) | Apache 2.0 | 0,984 | 65 | 1,76 |
| D-FINE X (COCO), tuiles 640 | Apache 2.0 | 0,989 | 102 | 1,49 |
| D-FINE X (COCO), entrée 640 | Apache 2.0 | 0,983 | 63 | 0,69 |
| D-FINE L (COCO) | Apache 2.0 | 0,981 | 63 | 1,02 |
| D-FINE X (Objects365 → COCO) | à vérifier | 0,980 | 58 | 1,76 |
| RT-DETRv2 R50 | Apache 2.0 | 0,953 | 69 | 1,26 |
| YOLO11m 4096 (référence) | AGPL | 0,976 | 19 | 0,37 |

**Pipeline complet** (moyenne des 5 extraits, IDF1 après correction par la couleur) :

| Détecteur | Meilleur tracker | IDF1 corrigé | Changements d'identifiant | Écart d'effectifs |
|---|---|---|---|---|
| YOLO11m (référence) | OC-SORT | 0,887 | 18,0 | 3,6 |
| **RF-DETR Medium** | OC-SORT | **0,881** | 30,0 | 3,0 |
| RF-DETR Medium | ByteTrack (supervision) | 0,881 | 32,8 | 2,4 |
| RF-DETR Medium | C-BIoU | 0,865 | 28,0 | 4,8 |
| D-FINE X (COCO) | ByteTrack | 0,848 | 34,2 | 4,0 |
| D-FINE L (COCO) | ByteTrack | 0,843 | 33,8 | 3,6 |
| RT-DETRv2 R50 | ByteTrack | 0,777 | 43,8 | 6,0 |

Conclusions :
- **RF-DETR Medium reste le meilleur détecteur sous Apache 2.0** : meilleur rappel, 3 à 7 fois plus rapide que D-FINE, moins de fausses détections, et le meilleur suivi. D-FINE (toutes variantes) et RT-DETRv2 sont écartés. RF-DETR Large n'apporte rien de plus que Medium.
- **Tracker : pas de gagnant net** entre OC-SORT, ByteTrack et C-BIoU avec RF-DETR (0,865 à 0,881) ; l'ordre change selon l'extrait. Le choix se fera en phase 4 sur des extraits jamais utilisés pour régler (pas de sur-réglage).
- **Écart restant avec YOLO** : surtout le nombre de changements d'identifiant (30 contre 18). C'est l'objet de la phase 4 (équipes robustes, Re-ID).
- **Reproductibilité Mac / Kaggle** : la non-régression YOLO sur Kaggle diffère légèrement de la référence mesurée sur le Mac (6 mesures hors tolérance, dont 118575 et 128057), alors que le code est le même : calcul GPU différent (CUDA contre MPS). `tests/regression/reference.json` ne vaut que pour le Mac ; sur Kaggle, il faut comparer des campagnes Kaggle entre elles.
- **Contrôle qualité YOLO11x** (150 images, 3 300 joueurs annotés) : 23 angles morts de RF-DETR (A, 0,15 par image, surtout des joueurs serrés sur 118575), 47 joueurs manqués par les deux (B), 1 654 personnes vues par les deux mais absentes des annotations (C, surtout hors terrain), 627 détections isolées de RF-DETR (D). Planches dans `qualite/2026-12-05/` de la campagne, à revoir à la main.

## Pourquoi le classement par équipe échoue sur 118575 et 128057 (phase 4.1, 5 décembre 2026)

Outil : [scripts/diagnostic_equipes.py](../scripts/diagnostic_equipes.py). Les annotations ne donnent pas l'équipe mais l'identité des 22 joueurs : on apparie nos trajectoires aux joueurs annotés et on regarde dans quelle classe chaque vrai joueur a été rangé (suivi YOLO11m + ByteTrack de `data/output/validation/`).

| Extrait | Vrais joueurs classés « arbitre » | Part des images d'un joueur rangées en arbitre | Joueurs partagés entre A et B |
|---|---|---|---|
| 117093:0 | 0 | 0 % | 2 |
| 117093:120 | 0 | 2 % | 4 |
| 118575:0 | **3** | **14 %** | 2 |
| 128057:0 | **5** | **23 %** | 0 |
| 132877:0 | 0 | 0 % | 0 |

**Cause principale : tout joueur un peu loin de la couleur de son équipe devient « arbitre ».** L'affinage (`classement.py`, étape 2) garde dans une équipe les trajectoires à moins de 3,2 écarts typiques de sa couleur médiane ; tout le reste est « gardien ou arbitre ». Or :
- l'écart typique est mesuré sur le **cœur** de l'équipe, qui rétrécit à chaque passe : sur 128057, l'équipe bleue ne garde que 7 joueurs, son écart tombe au minimum imposé (8 / 4 / 4 en Lab), et le seuil réel n'est plus que d'environ 13 unités de teinte ;
- la vraie variation d'un même maillot est plus grande : **soleil et ombre** (L de 63 à 119 pour les bleus de 128057, un blanc à L 158 au lieu de 222 dans l'ombre) et compression vidéo ;
- rien ne limite le nombre d'arbitres : la règle en accepte 7, alors qu'il n'y a qu'**un** arbitre central sur le terrain. Sur la planche de 128057, la ligne « arbitre » contient 5 joueurs bleus, 1 joueur blanc à l'ombre et un seul vrai arbitre (en noir). Sur 118575 : 2 joueurs beiges au soleil et 3 bleus.

Sur 117093 et 132877, les maillots sont très différents et l'éclairage plus égal : la marge suffit, d'où le succès sur ces extraits seulement (les seuils y avaient été réglés).

**Cause secondaire : des personnes hors du terrain deviennent gardiens.** Sur 128057, 3 personnes assises au banc (Y ≈ −0,4 m) sont rattachées au gardien B par la règle « même couleur, même camp », qui ne vérifie pas qu'elles sont sur le terrain.

**Hors classement : des trajectoires mélangent deux joueurs** (part d'images du joueur principal 0,5 à 0,7 sur quelques trajectoires de 118575). C'est un défaut du suivi (échange d'identifiant), traité par la correction et par l'étape 4.2 (vitesse impossible).

**Pistes pour 4.3 (méthode générale, sans réglage par extrait)** :
1. Décider « équipe A ou B » par la **comparaison des deux distances** (la plus proche gagne, avec une marge), pas par un seuil absolu.
2. N'appeler « arbitre » que les trajectoires loin **des deux** équipes, et **au plus un arbitre central présent à la fois** (contrainte du football).
3. Rendre la couleur moins sensible à l'ombre : poids de L réduit aussi à l'affinage, ou normalisation par la luminosité de la pelouse voisine.
4. Gardiens et morceaux rattachés : seulement sur le terrain (pas sur la touche ni au banc).

## Positions lissées et vitesses (phase 4.2, 5 décembre 2026)

Code : [scorefoot/suivi/lissage.py](../src/scorefoot/suivi/lissage.py), appliqué aux trajectoires corrigées (colonnes `X_lisse`, `Y_lisse`, `vitesse_m_s` de `trajectoires_corrigees.parquet`). Les positions brutes `X_m`, `Y_m` ne changent pas : non-régression identique.

**Mesure 1 : la coupe sur « vitesse impossible » ne sert pas à trouver les échanges d'identité.** Sur les 5 extraits (78 223 images de joueurs bien suivis, 134 vrais échanges) :

| | Vitesse médiane | p99 | p99,9 |
|---|---|---|---|
| Image à image (0,04 s), images normales | 3,1 m/s | 25 m/s | 72 m/s |
| Sur 0,2 s, images normales | 2,5 m/s | 12,4 m/s | 23,6 m/s |
| Sur 0,2 s, **aux vrais échanges** | **3,7 m/s** | | |

Un échange d'identité arrive quand deux joueurs se croisent, donc côte à côte : il n'y a pas de saut de position. Une coupe à 12 m/s sur 0,2 s aurait fait 889 fausses coupes pour 4 % des échanges trouvés. **Décision : pas de coupe sur la vitesse.** Les échanges restent l'affaire de la correction par la couleur et, plus tard, de la Re-ID.

**Mesure 2 : le bruit des positions gonfle la distance parcourue de moitié.** Le point au sol tremble (boîte qui change de taille quand un joueur est masqué, 1 pixel ≈ 0,5 m au fond du terrain).

| Lissage | Distance / distance annotée | Erreur de position p90 |
|---|---|---|
| Aucun | 154 % | 0,40 m |
| **Médiane puis moyenne sur 5 images (retenu)** | **101 %** | **0,40 m** |
| Médiane puis moyenne sur 9 images | 93 % | 0,44 m |
| Moyenne sur 13 images | 93 % | 0,47 m |

La référence est la distance des annotations légèrement lissée (0,2 s), car les boîtes annotées tremblent aussi. Les bouts de trajectoire sont prolongés par symétrie pour ne pas tirer un joueur en mouvement vers l'intérieur, et un trou de plus de 5 images coupe le lissage.

**Résultat sur les trajectoires corrigées** : 127 à 238 m/min au lieu de 217 à 325 m/min ; vitesse moyenne 1,9 à 3,7 m/s, p99 7,6 à 11 m/s. **Limite** : il reste des pointes au-dessus de 10 m/s (604 images sur les 5 extraits, environ 1,5 %) ; 28 % sont près d'un trou ou d'un recollage (morceaux mal raccordés), le reste vient de boîtes déformées pendant plusieurs images. La partie physique (B5) devra exclure ces pointes avant de calculer sprints et vitesse maximale.

## Correction du classement et validation sur des extraits jamais vus (phases 4.3 et 4.4, 5 décembre 2026)

**Méthode générale (4.3)**, dans [scorefoot/equipes/classement.py](../src/scorefoot/equipes/classement.py) :
1. **Un seul arbitre central** : parmi les cas à part restés sur le terrain, le plus éloigné des deux équipes, puis les morceaux de même couleur qui ne le chevauchent pas dans le temps (au plus 15 images).
2. **Gardiens et morceaux rattachés seulement sur le terrain** : les personnes au banc ne deviennent plus gardiens.
3. **Tous les autres cas à part rejoignent l'équipe la plus proche** (joueurs au soleil ou à l'ombre).
4. **Couleur des équipes pour les scores image par image** (pureté, correction) : écart typique mesuré sur toutes les images des joueurs de l'équipe (`ecart_couleur = "images"`), qui incluent soleil, ombre et postures. Sur les seules médianes des trajectoires, une ombre faisait basculer un joueur dans l'autre équipe et la correction le coupait à tort.

Trois variantes de ce dernier point ont été comparées : A (médianes des trajectoires, méthode d'origine), B (toutes les images), C (toutes les images pour la luminosité seulement). Le choix s'est fait sur des **extraits jamais utilisés pour régler** (4.4), avec [scripts/valider_variantes.py](../scripts/valider_variantes.py) : un seul suivi par extrait, puis chaque variante.

**IDF1 corrigé, 5 extraits de référence** :

| Version | 117093:0 | 117093:120 | 118575 | 128057 | 132877 | Moyenne |
|---|---|---|---|---|---|---|
| Avant (référence) | 0,974 | 0,868 | 0,773 | 0,779 | 0,955 | 0,870 |
| A | 0,974 | 0,867 | 0,821 | 0,902 | 0,955 | 0,904 |
| **B (retenue)** | **0,992** | **0,869** | 0,785 | **0,955** | 0,955 | **0,911** |
| C | 0,974 | 0,864 | 0,806 | 0,953 | 0,955 | 0,910 |

Écart d'effectifs : 11 → 0 sur 128057, 8 → 2 sur 118575, inchangé ailleurs. Plus aucun vrai joueur classé arbitre sur ces extraits.

**IDF1 corrigé, 4 extraits jamais vus** (118576 et 128058, à 0:00 et 2:00) :

| Version | 118576:0 | 118576:120 | 128058:0 | 128058:120 | Moyenne |
|---|---|---|---|---|---|
| Ancien code | 0,737 | 0,925 | 0,990 | 0,704 | 0,839 |
| A | 0,737 | 0,914 | 0,990 | 0,708 | 0,837 |
| **B (retenue)** | 0,749 | **0,968** | 0,972 | 0,695 | **0,846** |
| C | 0,737 | 0,925 | 0,990 | 0,704 | 0,839 |

Lecture honnête :
- Sur ces extraits, l'ancien classement ne se trompait déjà presque pas (1 joueur classé arbitre, effectifs identiques dans toutes les versions) : la nouvelle méthode **ne dégrade rien** là où l'ancienne marchait, et corrige les cas d'échec.
- B est la meilleure variante sur les deux jeux, mais l'écart avec C est faible (2 extraits gagnés, 2 perdus sur les jamais vus).
- **Changements d'identifiant** : ils augmentent sur 118575 et 128057 (7 → 9 sur 128057), parce que les joueurs auparavant retirés comme arbitres sont maintenant suivis et comptés ; l'IDF1, qui mesure tout ensemble, progresse nettement. Référence de non-régression mise à jour avec B.
- **Objectif de fin de phase 4 pas encore atteint** (IDF1 ≥ 0,90 partout) : 118575 (0,785), 118576:0 (0,749) et 128058:120 (0,695, 161 changements d'identifiant) restent bas. Le défaut restant n'est plus le classement mais **le suivi lui-même** (échanges d'identité entre joueurs qui se croisent) : c'est le travail de la Re-ID. Sur 118576:0, 1,8 personne en trop par image (bord de touche) reste à comprendre.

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
