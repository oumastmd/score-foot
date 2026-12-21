# Plan de refonte : code propre, testé et fiable

Objectif : passer des scripts du prototype à l'architecture de [08-architecture-code.md](08-architecture-code.md), **sans perdre les résultats déjà obtenus**, puis remplacer les dépendances interdites en usage commercial ([09-licences.md](09-licences.md)).

Règles pendant toute la refonte :
- **Le filet de sécurité d'abord** : on fige les résultats actuels comme référence avant de déplacer la moindre ligne de code.
- **Une phase = un ou plusieurs commits qui passent tous les tests.** On ne mélange jamais « déplacer du code » et « changer son comportement » dans le même commit.
- Chaque phase a un **critère de fin mesurable**. Tant qu'il n'est pas atteint, on ne passe pas à la suivante.

## Phase 0 : environnement et filet de sécurité ✅ (4 décembre 2026)

| Étape | Détail | Critère de fin |
|---|---|---|
| 0.1 | Script de téléchargement : télécharge les 4 vidéos de référence, les annotations et les points clés, avec reprise en cas de coupure et vérification SHA-256 | Un clone neuf retrouve exactement les mêmes fichiers |
| 0.2 | Figer les résultats actuels des 5 extraits dans `tests/regression/reference.json`, avec la version du code (commit) | Fichier versionné |
| 0.3 | Mettre la détection en cache (`detections.parquet`) pour les 5 extraits | Les étapes suivantes se relancent en quelques secondes |

**Fin de phase 0** : on peut répondre en quelques secondes à la question « est-ce que mon changement a dégradé quelque chose ? »

Réalisé :
- Téléchargement vérifié (aujourd'hui [scorefoot/donnees.py](../src/scorefoot/donnees.py), `scorefoot telecharger`) et [tests/regression/donnees.json](../tests/regression/donnees.json) : 9 fichiers, empreintes vérifiées, téléchargement public et restreint testés.
- Cache des détections dans `prototype_suivi.py` (`detections.parquet` + réglages dans `detections.json`, refus si les réglages changent, `--recalculer`, `--sans-video`). Vérifié sur les 5 extraits : trajectoires **identiques à l'octet près** entre l'ancien code, le nouveau code avec YOLO et le nouveau code depuis le cache.
- Non-régression (aujourd'hui [scorefoot/regression.py](../src/scorefoot/regression.py), `scorefoot regression`) et [tests/regression/reference.json](../tests/regression/reference.json) : 8 mesures contrôlées par extrait, avec sens et tolérance. Environ 2 minutes pour les 5 extraits depuis le cache, 10 à 12 minutes avec `--complet`. Deux exécutions successives donnent exactement les mêmes chiffres.

## Phase 1 : restructuration sans changement de comportement ✅ (4 décembre 2026)

| Étape | Détail | Critère de fin |
|---|---|---|
| 1.1 | Passer en **Python 3.12**, `pyproject.toml` avec dépendances épinglées | Les résultats de référence sont identiques en 3.12 |
| 1.2 | Créer `src/scorefoot/` et y déplacer le code par modules (`geometrie`, `suivi`, `equipes`, `evaluation`, `io`) | Résultats identiques à la référence, à la décimale près |
| 1.3 | `configs/defaut.toml` : sortir tous les seuils du code | Aucun nombre magique restant (vérifié par relecture) |
| 1.4 | `schemas.py` : vérification des contrats de données entre étapes | Un fichier mal formé fait échouer avec un message clair |
| 1.5 | `manifest.json` à chaque exécution | Chaque dossier de sortie dit avec quel code et quels réglages il a été produit |
| 1.6 | Interface en ligne de commande : `scorefoot suivi`, `equipes`, `correction`, `pipeline`, `regression`, `telecharger` | Les anciens scripts sont supprimés |
| 1.7 | `ruff`, typage, `logging` | `ruff check` sans erreur |

**Fin de phase 1** : même comportement, code rangé, `scorefoot regression` vert.

Réalisé :
- Python 3.12 (Homebrew) avec exactement les mêmes versions de numpy, pandas, scipy, opencv, supervision, torch et ultralytics. `SoccerNet` retiré (inutilisé). Dépendances séparées : cœur (licences permissives), `recherche` (Ultralytics AGPL, torch), `dev` (pytest, ruff, huggingface_hub).
- Paquet `src/scorefoot/` (voir l'arborescence dans [08-architecture-code.md](08-architecture-code.md)). Le calcul de l'IoU de l'évaluation passe de torchvision à numpy : l'évaluation ne dépend plus de torch.
- [configs/defaut.toml](../configs/defaut.toml) : 47 réglages, avec unité et justification. Une clé inconnue ou manquante fait échouer le chargement.
- Contrats de données sur `detections`, `trajectoires`, `equipes` et `trajectoires_corrigees`. `manifest.json` dans chaque dossier de sortie.
- Commande `scorefoot` ; les 6 anciens scripts et `requirements.txt` sont supprimés.
- `ruff check` et `ruff format` propres ; `logging` au lieu de `print` dans les étapes.
- **Vérification** : sur les 5 extraits, détections, trajectoires, équipes, trajectoires corrigées et résumés **identiques à l'octet près** entre l'ancien code (Python 3.9) et le nouveau paquet (Python 3.12), détection comprise (`scorefoot regression --complet`). La non-régression rapide passe de 2 à 1 minute (plus de sous-processus).
- Reste pour la phase 2 : les annotations de type sont présentes sur les fonctions publiques, mais aucun vérificateur de types n'est encore lancé.

## Phase 2 : tests ✅ (4 décembre 2026)

| Étape | Détail | Critère de fin |
|---|---|---|
| 2.1 | Tests unitaires de chaque module de calcul (liste dans [08-architecture-code.md](08-architecture-code.md)) | Tous les modules de calcul couverts, tests en moins de 30 s |
| 2.2 | Vidéo synthétique et faux détecteur : test d'intégration du pipeline complet | Le pipeline retrouve trajectoires et équipes sur la vidéo synthétique |
| 2.3 | Test de non-régression automatique sur les 5 extraits | `pytest -m regression` compare à `reference.json` avec tolérances |

**Fin de phase 2** : toute modification future est vérifiée par trois niveaux de tests.

Réalisé :
- **41 tests unitaires** (`tests/unitaires/`, moins d'une seconde) : configuration, contrats de données, cache, calibration, filtres, IoU et appariement, mesures de suivi (cas calculés à la main : suivi parfait, échange d'identifiant, personne en trop), couleur du maillot, K-means, classement (équipes, gardiens dont un sorti de sa surface, arbitre, arbitre assistant, équipe A à gauche), point de bascule, découpe (nette, faible, brève), recollage (consécutif, trop loin, autre équipe, échange entre adversaires), application et renumérotation. Les données de classement reprennent les couleurs mesurées sur le clip 117093.
- **5 tests d'intégration** (`tests/integration/`, environ 1 s) : le test génère une vidéo synthétique (22 joueurs, 2 gardiens, arbitre, arbitre assistant), des points clés et des annotations, puis lance les trois étapes avec un faux détecteur. Il vérifie le suivi, les effectifs (10 + 1 par équipe), la correction (22 trajectoires, aucun changement d'identifiant), les fichiers produits, le `manifest.json` et la réutilisation du cache.
- **Non-régression** dans pytest (`pytest -m regression`, environ 1 minute), ignorée proprement si les données ne sont pas là.
- **Contrôle par sabotage** : on casse volontairement un réglage (variable `SCOREFOOT_CONFIG`) et on vérifie qu'au moins un test échoue. Marge de découpe, seuil d'écarts, filtre des trajectoires et écart de recollage sont attrapés par les tests unitaires. Le seuil du premier tri des équipes (`seuil_autre`) n'est attrapé que par la non-régression : sur une scène synthétique propre, l'affinage rattrape même un seuil absurde. Les deux niveaux se complètent.
- **Fragilité trouvée par le test d'intégration** et enregistrée comme échec attendu (`xfail`) : quand une équipe est très homogène, un joueur dont la nuance s'écarte d'environ 10 unités de teinte est classé arbitre. À corriger en phase 4 ; le test passera alors au vert et `strict=True` obligera à retirer la marque.
- Pas encore de vérificateur de types (mypy) ni d'intégration continue sur GitHub : à décider.

## Phase 3 : remplacer les dépendances non commerciales ⏳ (en cours)

| Étape | Détail | Critère de fin |
|---|---|---|
| 3.1 | Interface `Detecteur` ; l'implémentation Ultralytics devient une option de recherche, non installée par défaut | Le pipeline tourne avec n'importe quel détecteur qui respecte l'interface |
| 3.2 | Détecteur **RF-DETR** (taille Medium ou Large, Apache 2.0), poids COCO, classe « personne » | Sur les 5 extraits : rappel de détection au moins égal à YOLO11m − 1 point, temps par image mesuré |
| 3.3 | Si RF-DETR est insuffisant : essayer D-FINE ou DEIM | Même critère |
| 3.4 | Remplacer le ByteTrack de `supervision` (déprécié) par `trackers` (Apache 2.0) ; comparer ByteTrack, OC-SORT et BoT-SORT | IDF1 au moins égal à la référence sur chaque extrait |
| 3.5 | Mettre à jour [09-licences.md](09-licences.md) | Plus aucune dépendance ❌ dans le produit |

**Fin de phase 3** : le pipeline n'utilise plus que des licences permissives, et les mesures n'ont pas reculé.

Avancement au 4 décembre 2026 :
- 3.1 ✅ Choix du détecteur dans la configuration (`moteur`), un cache par détecteur (`detections_<modèle>.parquet`).
- 3.2 ⚠️ RF-DETR Medium intégré (tuiles de 1088 px, float16, boîtes tronquées aux bords intérieurs retirées) : meilleur en détection seule (98,8 % contre 97,6 %), IDF1 corrigé équivalent en moyenne (0,867 contre 0,870), mais **critère non atteint sur 118575** (rappel après suivi −2,2 points). YOLO reste le détecteur par défaut. Détails dans [07-analyse-video-test.md](07-analyse-video-test.md).
- 3.3 Non lancé (D-FINE, DEIM) : à décider selon 3.4.
- 3.4 En cours : `trackers` demande numpy 2.
  - ✅ Passage à numpy 2, en deux changements séparés : `ultralytics` refuse numpy 2.0 à 2.3.4 sur Mac et `scipy` 1.13.1 refuse numpy 2.3 et plus. D'abord **scipy 1.13.1 → 1.16.3** (numpy inchangé), puis **numpy 1.26.4 → 2.3.5**. Après chacun : 50 tests verts et mesures de non-régression identiques. Non-régression complète avec numpy 2 : détections YOLO **identiques à l'octet près** sur les 5 extraits.
  - ✅ `trackers` 2.6.0 intégré (`suivi.tracker`), 13 tests unitaires. Comparaison de 6 trackers × 2 détecteurs ([07-analyse-video-test.md](07-analyse-video-test.md)) : **RF-DETR + C-BIoU** atteint le critère de rappel sur les 5 extraits et égale la référence en IDF1 corrigé moyen (0,871 contre 0,870), avec de meilleurs effectifs, mais recule sur l'identité dans 117093 (11 changements durables contre 4).
  - **Décision (5 décembre 2026)** : le produit sera **100 % RF-DETR + C-BIoU** (Apache 2.0). La bascule par défaut se fait **après la phase 4**, quand cette paire atteint la référence sur tous les extraits. D'ici là, YOLO reste la référence de mesure, et les améliorations de la phase 4 sont mesurées sur les deux pipelines.
  - YOLO11x sert d'**outil interne de contrôle qualité** (deuxième avis qui signale les désaccords, jamais source d'étiquettes) : règles dans [12-controle-qualite-yolo.md](12-controle-qualite-yolo.md).
- Outil ajouté : [scripts/video_validation.py](../scripts/video_validation.py), vidéo de contrôle qui signale chaque changement d'identifiant (14 sur 117093 : 11 accrochages de moins de 0,25 s et 3 changements durables d'un même joueur).

## Phase 4 : fiabiliser le suivi (fonctionnalités S3 et S4)

| Étape | Détail | Critère de fin |
|---|---|---|
| 4.1 ✅ | Comprendre les échecs du classement par équipe sur 118575 et 128057 (planches, couleurs, positions) | Cause écrite dans [07-analyse-video-test.md](07-analyse-video-test.md) (5 déc. 2026) |
| 4.2 ✅ | Lissage des positions en mètres et contrôle de vitesse | Fait le 5 déc. 2026 : lissage (distance 154 % → 101 %), tests unitaires, aucune régression. Coupe sur vitesse mesurée et écartée : les échanges se font à 3,7 m/s ([07](07-analyse-video-test.md)) |
| 4.3 ✅ | Corriger le classement (méthode générale, pas un réglage par extrait) | Fait le 5 déc. 2026 : arbitre central unique, gardiens sur le terrain, écart de couleur par image ; effectifs justes sur 128057 (écart 11 → 0), IDF1 moyen 0,870 → 0,911 |
| 4.4 ✅ | Ajouter des extraits de validation **jamais utilisés pour régler** (118576, 128058) | Fait le 5 déc. 2026 : aucune dégradation, variante retenue sur ces extraits (IDF1 moyen 0,846). Critère IDF1 ≥ 0,90 pas atteint partout : reste le suivi (Re-ID) |
| 4.5 ❌ | Détecter les échanges entre coéquipiers par continuité de mouvement (`scripts/diagnostic_identites.py`) | Essai du 6 déc. 2026, **abandonné** : presque tous les changements d'identifiant sont des bascules brèves au contact (boîtes qui se chevauchent), peu d'échanges durables ; IDF1 moyen 0,8539 → 0,8543, 128058:120 dégradé. Code retiré |
| 4.6 ✅ | Personnes en trop : rôle `hors_jeu` (trajectoire longue, immobile, collée à une ligne) et arbitre central cherché près de la couleur de ses assistants (`scripts/diagnostic_en_trop.py`) | Fait le 7 déc. 2026 sur 9 extraits : IDF1 moyen 0,8821 → 0,8871, personnes en trop 0,38 → 0,20, aucun extrait dégradé, non-régression identique. Un seul extrait bouge (118576:0 : 0,749 → 0,793). **Limite** : sur 132877:0 l'arbitre a la couleur de l'équipe B (écart 3,0 < seuil 3,2), la couleur seule ne le sépare pas ; il reste 1 personne en trop. Règles ajustées sur un cas : à confirmer sur de nouveaux extraits |
| 4.7 ✅ | Faisabilité du Re-ID par l'apparence sur 128058:120 (`scripts/essai_reid.py` : crops annotés de 42 px, ResNet18 **sans poids pré-entraînés**, test sur un match jamais vu ; retrouver un joueur parmi ses 11 coéquipiers) | 7 déc. 2026. **Go** (critère ≥ 60 %). Hasard 9 %. Modèle généraliste (DINOv2-small) 35 % et histogramme de couleur 38 % : insuffisants. Modèle entraîné sur 117093 + 118575 + 132877 : **76 %** en prototype de 10 s, 54 % sur un seul crop. 118575 seul : 58 % / 41 %. Avec 128057 en plus (même match probable que 128058, mêmes maillots côtés inversés) : 74 % / 55 %, aucune fuite visible. Limites : boîtes annotées (meilleur cas), 3 matchs d'entraînement ; il faut comparer des **morceaux de piste de plusieurs secondes**, pas des images seules. Rien intégré au pipeline |
| 4.8 ❌ | Coupe par apparence + recollage avec coût d'apparence sur les **vraies pistes** de 128058:120 (`scripts/essai_reid_pistes.py`, modèle 4.7) | 7 déc. 2026, **pas d'intégration** : IDF1 actuel 0,6952 ; recollage par apparence seul 0,6858 ; coupe + recollage 0,58 à 0,69 selon le seuil. La détection de changement d'identité est bonne (AUC 0,93 sur 2 287 fenêtres) mais le recollage ne suit pas : même avec des **coupes parfaites** (morceaux purs à 97 %) on n'obtient que 0,686 (apparence) ou 0,704 (recollage actuel) ; même un recollage parfait des liens admissibles plafonne à 0,80. Cause : discrimination d'apparence entre morceaux modeste (AUC 0,75, 60 vrais candidats contre 188 faux) et 20 % des vraies liaisons refusées par les garde-fous (écart > 3 s, chevauchement, distance). Piste restante : associer par apparence **pendant** le suivi (BoT-SORT + Re-ID), pas après |
| 4.9 ✅ | Alignement des actions annotées sur nos clips (`src/scorefoot/actions/alignement.py`) et critère A (`scripts/critere_a.py`) | 7 déc. 2026. Les clips de 4 minutes sont des extraits de mi-temps : position trouvée avec le ballon et les joueurs (écart médian 1,7 à 2,5 m contre au moins 3,3 m pour le suivant, sans retournement d'axe, 6 matchs sur 6). 128057 et 128058 sont deux fenêtres de la même mi-temps (décalages 3 et 5 944). Lien joueur annoté ↔ piste par vote et affectation un-pour-un, contrainte d'équipe : accord 59 à 70 % des actions, limite connue (le ballon annoté est à environ 2 m de l'acteur). Critère A : **79,2 %** (83,2 % à ±0,5 s) sur 125 actions : juste sous les 80 % ; la mesure reflète surtout la continuité d'identité, peu sensible aux erreurs du lien |
| 4.10 ✅ | Clips lisibles : vue recadrée qui suit le joueur (centre lissé 1 s, pieds à 60 % de la hauteur), ellipse et numéro (`clips/rendu.py`), trous de piste comblés | 7 déc. 2026, contrôle visuel sur 117093 : joueur au centre, entouré, contexte visible (1280 × 720). 6 tests |
| 4.11 | Faisabilité du ballon (S5) : RF-DETR COCO « sports ball » en tuiles aux images des actions de 117093 (`scripts/essai_ballon.py`) | 7 déc. 2026. 100 actions (hors sorties de jeu). Confiance ≥ 0,2 : 27 % à moins de 3 m, 50 % à moins de 6 m, 0,9 à 1,2 fausse détection par image ; ≥ 0,05 : 40 % / 72 % mais 21 fausses détections par image. Ballon de 10 px. **Pas assez en détection seule** ; le rappel des candidats à bas seuil (72 % à 6 m) laisse de la marge à un suivi temporel (ballon continu, vitesse bornée). La position annotée n'est précise qu'à environ 2 m, ce qui limite la mesure |
| 4.12 ❌ | Suivi temporel du ballon (programmation dynamique sur les candidats, `src/scorefoot/ballon/trajectoire.py`, 5 tests) mesuré sur 117093, 2 minutes, 42 actions (`scripts/essai_ballon_suivi.py`) | 7 déc. 2026. **Pas d'amélioration** : à moins de 3 m, 13 % (0–60 s) et 22 % (60–120 s), identique au meilleur candidat seul ; à 6 m, 26 % et 48 %. Le chemin couvre 100 % des images : avec environ 20 candidats par image, des chaînes de fausses détections respectent toujours la vitesse maximale. Les réglages (biais, rupture, vitesse) ne changent presque rien. Le bon candidat est souvent présent (72 % à 6 m) mais mal classé : il faut un **détecteur de ballon affiné** (phase 5), pas plus de logique après coup |
| 4.13 ❌ | Détecteur de ballon affiné : RF-DETR Medium sur TeamTrack (football, caméra fisheye fixe), 10 époques, tuiles de 640 px, GPU T4, 35 min, 1 189 ballons d'entraînement (`src/scorefoot/ballon/entrainement.py`, étape de campagne `ballon`, `scripts/essai_ballon_modele.py`) | 9-21 déc. 2026, mesure sur 117093 (100 actions, autre caméra) : confiance ≥ 0,2 : 30 % à moins de 3 m, 50 % à moins de 6 m, 1,4 fausse détection par image (générique : 27 % / 50 % / 1,2). À bas seuil (≥ 0,05) : 35 % / 63 % avec 5,5 fausses détections par image contre 40 % / 72 % avec 22. **Moins de fausses détections, pas plus de rappel.** Causes probables : peu de clips (environ 10), changement de domaine, étiquettes estimées quand le ballon est caché, validation faite sur un clip aussi présent à l'entraînement (optimiste : F1 0,75 / rappel 0,62). Pistes : soustraction du fond (caméra fixe), modèle multi-images type TrackNet, plus de données |

**Fin de phase 4** : critères de la version 1 sur le suivi atteints (équipes correctes et IDF1 ≥ 0,90 partout).

## Phase 5 : entraîner notre propre détecteur

Affiner RF-DETR sur SoccerTrack v2 (CC BY 4.0) avec **4 classes** : joueur, gardien, arbitre, ballon.

- **Étiquettes : les annotations humaines de SoccerTrack v2**, pas les prédictions de YOLO. Elles sont meilleures (YOLO voit une vingtaine de personnes en trop par image et rate le ballon) et elles évitent tout risque de licence : Ultralytics considère que tout modèle « dérivé » de YOLO tombe sous l'AGPL, et entraîner un modèle sur ses prédictions (distillation) est une zone grise juridique.
- **À vérifier avant de lancer** : que `gsr/` contient bien des boîtes pour les gardiens et les arbitres (les boîtes de `boxes.parquet` ne couvrent que les 22 joueurs). Pour le **ballon**, la trajectoire de SoccerTrack est interpolée entre les actions : elle ne suffit pas comme étiquette image par image. Il faudra des images de ballon annotées par ailleurs (datasets CC BY 4.0, ou nos propres annotations).
- **YOLO11 sert seulement de référence à battre**, en local, pour la recherche. Jamais comme source d'étiquettes.
- **Séparation par match**, jamais par image : entraînement sur 117092, 118576, 118577, 118578, 128058, 132831 ; les 4 matchs des tests de non-régression (117093, 118575, 128057, 132877) ne sont jamais vus à l'entraînement.
- **Boucle d'expériences automatisée (possible)** : un agent modifie un réglage, entraîne, évalue sur les matchs de validation et garde ce qui améliore. Garde-fous : un jeu de test final jamais montré à la boucle, un budget de temps et de calcul fixé à l'avance, chaque essai noté (réglages, résultats, commit).
- Calcul : un affinage sur le Mac est possible mais lent ; un GPU cloud loué à l'heure est plus réaliste. Comparaison des offres : [11-gpu-cloud.md](11-gpu-cloud.md) (recommandation : tester sur Kaggle, entraîner sur RunPod).

## Ensuite

Les fonctionnalités de [00-version-1.md](00-version-1.md), dans l'ordre prévu (mini-carte, bloc, physique, ballon, possession, clips...). Chaque nouvelle fonctionnalité arrive avec ses tests unitaires et ses mesures dans `reference.json`.

## Risques et parades

| Risque | Parade |
|---|---|
| RF-DETR moins bon que YOLO11 sur les petits joueurs du fond | Tuiles (`sahi`, MIT) ; affinage (phase 5) ; D-FINE ou DEIM |
| Sur-réglage des seuils sur les extraits de référence | Extraits de validation séparés, jamais utilisés pour régler (étape 4.4) |
| Résultats différents entre Python 3.9 et 3.12, ou entre versions de bibliothèques | Phase 1.1 vérifie l'égalité avant tout autre changement ; versions épinglées |
| Mac lent pour la détection | Cache des détections ; GPU cloud plus tard |
| Dataset de test trop homogène (un seul stade, caméra panoramique assemblée) | Ajouter une vidéo filmée au téléphone dès que possible |

## Avis sur les conseils reçus d'un autre agent (4 décembre 2026)

| Conseil | Avis |
|---|---|
| Ne pas réduire l'image à 640 px ; tuiles avec SAHI | ✅ Juste. Déjà fait : détection en pleine résolution (4096 px). Les tuiles n'apportaient rien pour les joueurs (testé), mais SAHI (MIT) est à essayer pour le **ballon** |
| Affiner YOLO11 avec 4 classes (joueur, gardien, arbitre, ballon) | ✅ Bonne idée sur les 4 classes, ❌ **mais pas avec YOLO11 : AGPL-3.0**, incompatible avec un produit commercial fermé. Même idée avec RF-DETR (phase 5) |
| Tracker avec Re-ID : BoxMOT, StrongSORT, OSNet | ⚠️ **BoxMOT est en AGPL-3.0** : à éviter. Utiliser `trackers` (Apache 2.0) et une Re-ID à nous ou `torchreid` (MIT, poids à vérifier) |
| K-means sur la couleur des maillots pour interdire les échanges entre équipes | ✅ Déjà fait (`equipes.py`, `correction_suivi.py`), à fiabiliser (phase 4) |
| Masque du terrain avant le suivi | ✅ Déjà fait (filtre à 6 m des lignes, puis filtre des trajectoires) |
| Kalman réglé sur la vitesse humaine | ✅ Utile. ByteTrack contient déjà un Kalman en pixels ; on ajoute un contrôle de vitesse en mètres (étape 4.2) |
| Une seule homographie pour tout le match | ⚠️ Vrai pour une caméra simple. **Faux pour SoccerTrack**, dont le panorama est assemblé à partir de plusieurs caméras : une seule homographie ne colle pas, d'où la spline « thin plate » actuelle |
