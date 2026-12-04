# Architecture du code (cible)

Ce document décrit **comment le code doit être organisé** pour être propre, testable et fiable. Il complète [02-architecture-technique.md](02-architecture-technique.md), qui décrit le pipeline du produit. Le passage de l'état actuel à cette cible suit [10-plan-refonte.md](10-plan-refonte.md).

## Principes

1. **Un paquet Python, pas des scripts.** Le code vit dans `src/scorefoot/`. Les scripts actuels deviennent des commandes d'une seule interface en ligne de commande.
2. **Le cœur ne lit ni n'écrit de fichiers.** Les fonctions de calcul reçoivent des tableaux ou des objets et renvoient des tableaux ou des objets. La lecture et l'écriture (vidéo, Parquet, JSON) sont isolées dans `io/`. C'est ce qui rend les tests unitaires possibles sans vidéo.
3. **Une étape = une responsabilité = un fichier de sortie.** Chaque étape du pipeline lit les sorties de l'étape précédente et écrit les siennes. On peut relancer une étape seule.
4. **Contrats de données explicites.** Chaque fichier échangé entre étapes a un schéma (colonnes, types, unités), vérifié à l'écriture et à la lecture. Une colonne manquante ou en pixels au lieu de mètres doit faire échouer le pipeline tout de suite, pas trois étapes plus loin.
5. **Tous les seuils dans la configuration.** Aucun nombre magique dans le code. Chaque seuil a un nom, une unité, une valeur par défaut et la mesure qui l'a justifié (quel extrait, quelle date).
6. **Déterminisme et traçabilité.** Même vidéo + même configuration + même version du code = mêmes résultats. Chaque exécution écrit un `manifest.json` : commit git, configuration complète, versions des bibliothèques, empreinte de la vidéo, durée de chaque étape.
7. **Le détecteur est remplaçable.** Le reste du pipeline ne dépend que d'une interface `Detecteur`. Changer de modèle (Ultralytics → RF-DETR) ne touche qu'un fichier.
8. **Pas de dépendance AGPL ou non commerciale** dans le produit : voir [09-licences.md](09-licences.md).

## Arborescence

État réel après la phase 1 de la refonte (4 décembre 2026). Les dossiers marqués « plus tard » arriveront avec leurs fonctionnalités.

```
score-foot/
├── pyproject.toml              # paquet, dépendances épinglées (cœur / recherche / dev), pytest, ruff
├── configs/
│   └── defaut.toml             # tous les seuils, avec unité et justification
├── src/scorefoot/
│   ├── config.py               # chargement de la configuration ; clé inconnue ou manquante = erreur
│   ├── schemas.py              # contrats de données entre étapes, vérifiés à l'écriture et à la lecture
│   ├── manifest.py             # traçabilité de chaque exécution (manifest.json)
│   ├── cli.py                  # commande `scorefoot` : suivi, equipes, correction, pipeline, regression, telecharger
│   ├── regression.py           # test de non-régression sur les extraits de référence
│   ├── donnees.py              # téléchargement et vérification SHA-256 des données de test
│   ├── etapes/                 # les étapes du pipeline : lecture, calcul, écriture, manifest
│   │   ├── suivi.py
│   │   ├── equipes.py
│   │   └── correction.py
│   ├── io/
│   │   ├── video.py            # informations d'une vidéo, écriture ffmpeg
│   │   └── soccertrack.py      # annotations du dataset de test
│   ├── geometrie/
│   │   └── calibration.py      # pixels ↔ mètres (spline ; plus tard homographie)
│   ├── detection/
│   │   ├── interface.py        # Detecteur : image → boîtes, scores, classes
│   │   ├── cache.py            # cache des détections, refusé si les réglages ont changé
│   │   └── yolo_ultralytics.py # recherche uniquement (AGPL) ; plus tard : rfdetr.py (Apache 2.0)
│   ├── suivi/
│   │   ├── filtres.py          # filtre du terrain, filtre des trajectoires
│   │   ├── en_ligne.py         # ByteTrack (`supervision` ; plus tard `trackers`)
│   │   └── correction.py       # découpe aux échanges, recollage, renumérotation
│   ├── equipes/
│   │   ├── couleur.py          # couleur du maillot d'une boîte
│   │   └── classement.py       # équipes, gardiens, arbitres, pureté
│   ├── evaluation/
│   │   └── metriques.py        # IoU, appariement hongrois, rappel, IDR, IDF1, changements
│   ├── visu/
│   │   └── annotations.py      # vidéos annotées, planche de vignettes (aucun calcul)
│   ├── ballon/                 # plus tard
│   ├── possession/             # plus tard
│   ├── clips/                  # module A, plus tard
│   └── tactique/               # module B, plus tard
├── tests/
│   ├── unitaires/              # phase 2 : rapides, sans vidéo, sans GPU
│   ├── integration/            # phase 2 : vidéo synthétique et faux détecteur
│   └── regression/             # donnees.json (empreintes) et reference.json (mesures attendues)
├── scripts/                    # recherche ponctuelle, hors du paquet (test_detection.py)
└── docs/
```

Principe de découpage : **`etapes/` est le seul endroit qui lit et écrit des fichiers** (avec `io/`, `visu/` et `manifest.py`). Les modules de calcul (`geometrie`, `suivi`, `equipes`, `evaluation`) reçoivent et renvoient des tableaux : c'est ce qui permet de les tester sans vidéo.


## Contrats de données entre étapes

| Fichier | Étape qui l'écrit | Colonnes principales | Unités |
|---|---|---|---|
| `detections.parquet` | détection | `frame`, `x1`, `y1`, `x2`, `y2`, `conf`, `classe` | pixels |
| `trajectoires.parquet` | suivi en ligne + filtres | `frame`, `track_id`, boîte, `X_m`, `Y_m`, `garde` | pixels et mètres |
| `couleurs.parquet` | couleur des maillots | `frame`, `track_id`, `L`, `a`, `b` | Lab OpenCV (0-255) |
| `equipes.parquet` | classement | `track_id`, `equipe`, `role`, `distance`, `purete` | écarts typiques |
| `trajectoires_corrigees.parquet` | découpe + recollage | `frame`, `joueur_id`, `equipe`, `role`, boîte, `X_m`, `Y_m` | pixels et mètres |
| `manifest.json` | chaque exécution | commit, configuration, versions, empreintes, durées | |

**La détection est mise en cache.** C'est l'étape la plus lente : environ 2 minutes pour 30 s de vidéo sur le Mac, contre quelques secondes pour toutes les suivantes. Les étapes après la détection se relancent à partir de `detections.parquet`, ce qui permet d'itérer et de tester en quelques secondes.

## Architecture du suivi fiable

Le suivi se fait en deux temps : **en ligne**, image par image, puis **hors ligne**, sur tout le match. Comme la vidéo est traitée après coup, on peut utiliser le futur pour corriger le passé.

```
Détections (pixels)
  │
  ▼  [1] Filtre terrain : pieds à moins de 6 m des lignes (calibration)
  │
  ▼  [2] Suivi en ligne : ByteTrack ou OC-SORT (`trackers`, Apache 2.0)
  │      → morceaux de trajectoire courts mais sûrs
  │
  ▼  [3] Filtre des trajectoires : durée minimale, part du temps sur le terrain
  │
  ▼  [4] Positions en mètres, lissées ; contrôle de vitesse (un joueur ne dépasse pas ~10 m/s)
  │      → un saut impossible signale un échange d'identifiant : on coupe
  │
  ▼  [5] Couleur du maillot → équipe, gardien, arbitre par morceau
  │
  ▼  [6] Cohérence de couleur : bascule nette vers l'adversaire → on coupe
  │
  ▼  [7] Recollage global : affectation optimale des fins vers les débuts
  │      (même équipe, temps et distance atteignables, apparence proche)
  │
  ▼  [8] Plus tard : Re-ID par l'apparence et numéros (OCR) pour les échanges
         entre coéquipiers et les longues absences
```

Règle de conception : **mieux vaut couper trop que fusionner à tort.** Une trajectoire coupée en deux se recolle à l'étape 7. Deux joueurs fusionnés dans une même trajectoire produisent de faux clips et de fausses statistiques, et c'est beaucoup plus difficile à défaire.

## Qualité du code

- **Formatage et analyse statique** : `ruff` (format + lint), lancé avant chaque commit.
- **Typage** : annotations de type sur toutes les fonctions publiques.
- **Journalisation** : module `logging`, pas de `print` dans le paquet.
- **Erreurs** : exceptions explicites, avec un message qui dit quoi faire. Jamais d'erreur silencieuse.
- **Docstrings en français** : ce que fait la fonction, ses unités, ses hypothèses.
- **Dépendances épinglées** dans `pyproject.toml` ; Python 3.12 (les bibliothèques Apache visées demandent Python ≥ 3.10).

## Stratégie de tests

### 1. Tests unitaires (`tests/unitaires/`, quelques secondes, à chaque modification)

Chaque fonction de calcul est testée sur des données fabriquées, avec un résultat connu d'avance. Exemples :

| Module | Exemple de test |
|---|---|
| `geometrie/calibration` | une grille de points connue : l'aller-retour pixels → mètres → pixels revient au point de départ à 1 px près |
| `equipes/couleur` | une boîte bleue sur fond vert : la pelouse est retirée et la couleur trouvée est bleue |
| `equipes/classement` | 10 trajectoires bleues, 10 blanches, 1 noire, 1 jaune près d'un but : les rôles attendus sortent |
| `equipes/coherence` | une série de scores avec une bascule nette à l'image 100 : la coupe tombe à l'image 100 ± 2 ; une baisse faible ne coupe pas |
| `suivi/recollage` | deux morceaux qui se suivent au même endroit sont recollés ; deux morceaux trop éloignés ne le sont pas |
| `suivi/lissage` | un saut de 5 m en 0,04 s est détecté |
| `evaluation/metriques` | cas jouets dont l'IDF1 et le nombre de changements sont calculés à la main |
| `io/tables` | un fichier sans la colonne `X_m` est refusé avec un message clair |

### 2. Tests d'intégration (`tests/integration/`, moins d'une minute)

Une petite vidéo synthétique est générée par le test : terrain vert, rectangles de couleur qui se déplacent et se croisent. Le pipeline complet doit retrouver les trajectoires et les équipes. Le détecteur est remplacé par un faux détecteur qui renvoie les boîtes connues : on teste toute la logique sans dépendre d'un modèle.

### 3. Tests de non-régression vidéo (`tests/regression/`, à lancer avant chaque commit qui touche au pipeline)

- **Extraits de référence** : les 5 extraits de 30 s de SoccerTrack v2 déjà traités (117093 à 0:00 et 2:00, 118575, 128057, 132877). On en ajoutera, en particulier une vidéo filmée au téléphone.
- **Résultats attendus versionnés** : `tests/regression/reference.json`, avec pour chaque extrait les mesures (rappel, IDF1, changements d'identifiant, joueurs par équipe, arbitres) et une **tolérance**.
- **Règle** : un changement est refusé si une mesure se **dégrade** au-delà de la tolérance sur **un seul** extrait. Si une mesure **s'améliore**, on met à jour `reference.json` dans le même commit, en expliquant pourquoi dans le message de commit.
- **Deux vitesses** : le mode rapide réutilise les détections en cache (quelques secondes par extrait) ; le mode complet relance aussi la détection (environ 2 minutes par extrait), obligatoire quand on change de détecteur.
- Les vidéos ne sont pas dans git. Un script les télécharge et vérifie leur empreinte SHA-256, pour être sûr de tester sur les mêmes fichiers.

## Ce qui ne change pas

Les décisions de [CLAUDE.md](../CLAUDE.md) restent valables : pipeline de vision déterministe (pas un agent), pas de réentraînement sur les vidéos des clients, caméra tactique d'abord.
