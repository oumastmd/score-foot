# Recherche et résultats : ce qu'on a essayé, mesuré et choisi

Ce document raconte **la démarche** du projet : chaque question posée, chaque test fait, chaque chiffre mesuré, et **pourquoi** on a gardé ou écarté chaque méthode. Il complète les fichiers techniques ([07](07-analyse-video-test.md) pour les mesures détaillées, [10](10-plan-refonte.md) pour le plan par phases, [09](09-licences.md) pour les licences). Dernière mise à jour : 21 décembre 2026.

> **Résumé en anglais.** score-foot turns a fixed tactical-camera football video into per-player clips and tactical analysis. This repository is a research prototype. The detection/tracking/team-classification pipeline reaches a mean IDF1 of 0.887 over 9 held-out 30-second extracts (all permissive licences: RF-DETR + C-BIoU, Apache 2.0). Several ideas were tested and **rejected with measurements** (motion-based swap detection, appearance Re-ID, temporal ball tracking); the ball remains the main open problem. Every number below is reproducible from the code and the test data (see "Reproduire").

## Sommaire

1. [Le problème et la méthode retenue](#1-le-problème-et-la-méthode-retenue)
2. [Données et façon de mesurer](#2-données-et-façon-de-mesurer)
3. [Choix du détecteur](#3-choix-du-détecteur)
4. [Choix du tracker](#4-choix-du-tracker)
5. [Équipes, gardiens, arbitres](#5-équipes-gardiens-arbitres)
6. [Positions lissées et vitesses](#6-positions-lissées-et-vitesses)
7. [Essais écartés pour l'identité des joueurs](#7-essais-écartés-pour-lidentité-des-joueurs)
8. [Module A : clips par joueur](#8-module-a--clips-par-joueur)
9. [Le ballon : le point dur](#9-le-ballon--le-point-dur)
10. [Exécuter sur Kaggle : ce qui a marché et pourquoi](#10-exécuter-sur-kaggle--ce-qui-a-marché-et-pourquoi)
11. [Licences et règles de travail](#11-licences-et-règles-de-travail)
12. [Limites actuelles et suite](#12-limites-actuelles-et-suite)
13. [Reproduire](#13-reproduire)

---

## 1. Le problème et la méthode retenue

**Objectif.** À partir de la vidéo d'un match filmé par une caméra tactique fixe (tout le terrain dans l'image), produire sur le même suivi des joueurs : (A) un clip par joueur pour chacune de ses actions avec le ballon, (B) une analyse tactique (mini-carte, bloc, physique, rapport).

**Méthode retenue : un pipeline de vision par ordinateur déterministe**, pas un agent de langage qui « décide » :

```
vidéo 4096×1080 → détection des personnes (RF-DETR, tuiles pleine résolution)
               → suivi (C-BIoU / OC-SORT)  → positions sur le terrain (calibration en mètres)
               → équipes / gardiens / arbitres (couleur des maillots)
               → correction du suivi (découpe aux échanges d'identifiant, recollage)
               → positions lissées, vitesses → clips (module A) / analyse (module B)
```

**Pourquoi cette méthode plutôt qu'une autre ?**
- **Mesurable.** Chaque étape se mesure contre des annotations humaines (rappel, IDF1). Un agent de langage ne donnerait ni chiffres reproductibles ni garantie de licence.
- **Pas de dépendance cachée.** Chaque modèle et chaque bibliothèque est choisi pour sa licence (voir §11) : le but est un produit commercial possible, pas seulement une démonstration.
- **Tout est configurable et tracé.** Tous les seuils sont dans [`configs/defaut.toml`](../configs/defaut.toml) avec leur unité et la mesure qui les justifie ; chaque exécution écrit un `manifest.json` (commit, réglages, versions, empreintes).

## 2. Données et façon de mesurer

- **Données : SoccerTrack v2** (matchs universitaires, caméra panoramique fixe, 4096×1080 à 25 i/s, licence CC BY 4.0). Les vidéos et annotations ne sont **pas** dans ce dépôt (voir [`CREDITS.md`](../CREDITS.md)).
- **Extraits** : 30 secondes par extrait. 5 extraits servent à **régler** (117093 à 0:00 et 2:00, 118575, 128057, 132877) ; 4 autres (118576 et 128058, à 0:00 et 2:00) servent à **valider** : ils n'ont jamais servi à régler un seuil. C'est la règle anti-sur-réglage du projet.
- **Mesures** : rappel de détection (IoU ≥ 0,5), **IDF1** (qualité de l'identité des joueurs sur toute la durée), IDR, nombre de changements d'identifiant, personnes en trop par image, effectifs par équipe (une image type doit montrer 10 joueurs de champ + 1 gardien par équipe et 1 arbitre central).
- **Contrôle** : l'IDF1 est recalculé au sens standard (affectation globale, TrackEval) ; l'écart avec notre mesure est de 0,001 à 0,006, donc les chiffres sont fiables.
- **Non-régression** : toute modification passe 118 tests (unitaires et d'intégration, environ 2 s) et une comparaison vidéo sur les extraits de référence (environ 1 min). Une mesure qui se dégrade sur un seul extrait bloque le commit.

## 3. Choix du détecteur

**Question** : quel détecteur de personnes, sous licence permissive, retrouve les joueurs minuscules (environ 40 px de haut) du fond du terrain ?

Constat de départ : **YOLO11 (Ultralytics) est sous AGPL-3.0**, incompatible avec un produit commercial fermé. Il sert seulement d'outil de contrôle interne ([`docs/12`](12-controle-qualite-yolo.md)) : aucune de ses sorties n'est copiée dans des données ou des modèles.

Banc de détecteurs (50 images, 10 par extrait ; GPU Tesla T4 sur Kaggle) :

| Détecteur (tuiles 1088 px) | Licence | Rappel | s / image |
|---|---|---|---|
| **RF-DETR Medium, float16** | Apache 2.0 | **0,991** | **0,26** |
| RF-DETR Large | Apache 2.0 | 0,989 | 0,25 |
| D-FINE X | Apache 2.0 | 0,984 | 1,76 |
| D-FINE L | Apache 2.0 | 0,981 | 1,02 |
| RT-DETRv2 R50 | Apache 2.0 | 0,953 | 1,26 |
| YOLO11m (référence, AGPL) | AGPL | 0,976 | 0,37 |

**Décision : RF-DETR Medium, en tuiles de 1088 px, float16.**
- **Les tuiles sont indispensables.** En image entière réduite, RF-DETR perd les joueurs du fond (69 à 72 % de rappel contre 98,8 % en tuiles).
- Le modèle Large n'apporte rien de plus que Medium ; D-FINE est 4 à 7 fois plus lent et moins bon ; RT-DETRv2 est nettement moins bon.
- **Piège rencontré et corrigé** : un joueur coupé par le bord d'une tuile était détecté deux fois (boîte tronquée + boîte entière) ; on retire les boîtes tronquées aux bords intérieurs des tuiles.

## 4. Choix du tracker

6 trackers (bibliothèque `trackers`, Apache 2.0) × 2 détecteurs × 5 extraits, à détections identiques (cache).

| Détecteur / tracker | IDF1 corrigé | Changements d'ID | Écart d'effectifs |
|---|---|---|---|
| YOLO11m / OC-SORT | 0,873 | 22,2 | 4,0 |
| RF-DETR / OC-SORT | 0,866 | 32,2 | 2,8 |
| **RF-DETR / C-BIoU** | **0,871** | 26,0 | **2,8** |
| RF-DETR / ByteTrack | 0,867 | 31,0 | 3,2 |
| RF-DETR / BoT-SORT (sans compensation de caméra) | 0,854 | 25,8 | 4,0 |
| RF-DETR / SORT | 0,822 | 37,8 | 2,6 |

**Décision : RF-DETR + C-BIoU** (OC-SORT équivalent). **Aucun tracker ne domine** sur tous les extraits ; l'ordre change selon l'extrait. On ne cherche donc pas un tracker magique : l'identité se corrige ensuite par la couleur (§5).

Deux pièges évités : la bibliothèque renvoie aussi des détections non suivies (identifiant -1) et son seuil de « détection sûre » par défaut (0,6) écarte les joueurs détectés avec une confiance plus faible ; nous l'alignons sur 0,25.

## 5. Équipes, gardiens, arbitres

**Méthode** : la couleur du haut du maillot (zone de la boîte, pelouse retirée) de chaque trajectoire, classée en deux équipes (K-means pondéré puis écarts typiques par équipe), puis : gardien (cas à part le plus proche de chaque but), arbitres assistants (le long d'une touche), un seul arbitre central.

**Pourquoi la couleur ?** C'est le signal le plus simple et le plus robuste d'un vêtement, et il fournit gratuitement de quoi **détecter les échanges d'identifiant entre adversaires** : un joueur dont la couleur change d'équipe pendant plus d'une seconde a changé de trajectoire. On coupe là et on recolle les morceaux.

**Échecs diagnostiqués (4 et 5 décembre)** : sur 118575 et 128057, de vrais joueurs étaient pris pour des arbitres (soleil et ombre font varier la luminosité du blanc), puis retirés ; la correction dégradait alors le suivi.

**Corrections, validées sur des extraits jamais vus** :
1. un **seul arbitre central** à la fois (contrainte du football), plus les morceaux de même couleur qui ne se chevauchent pas ;
2. gardiens et morceaux rattachés **seulement sur le terrain** (le remplaçant assis près du but n'est plus gardien) ;
3. écart de couleur typique mesuré **sur toutes les images** des joueurs de l'équipe (et pas sur les médianes de trajectoires), ce qui tolère l'ombre ;
4. rôle **« hors jeu »** : trajectoire d'au moins 10 s, immobile et collée à une ligne (remplaçant, staff) ;
5. l'arbitre central est cherché **près de la couleur de ses assistants** (même tenue).

| Étape | IDF1 moyen |
|---|---|
| Avant la phase 4 (5 extraits de réglage) | 0,870 |
| Après classement corrigé (4.3), mêmes 5 extraits | **0,911** (128057 : 0,779 → 0,955) |
| Variantes sur 4 extraits jamais vus | ancien 0,839 ; retenue **0,846** |
| 9 extraits, avant / après 4.6 (hors-jeu, arbitre) | 0,8821 → **0,8871** (personnes en trop 0,38 → 0,20) |

Résultat final par extrait : 117093 (0:00) 0,992 · 118576 (2:00) 0,968 · 128058 (0:00) 0,972 · 128057 0,955 · 132877 0,955 · 117093 (2:00) 0,869 · 118576 (0:00) 0,793 · 118575 0,785 · 128058 (2:00) 0,695.

**Limite connue** : sur 132877, l'arbitre porte la couleur de l'équipe B (écart 3,0 pour un seuil à 3,2) : la couleur seule ne le sépare pas.

## 6. Positions lissées et vitesses

Le point au sol d'une boîte tremble d'une image à l'autre (la boîte change de taille quand un joueur est masqué ; 1 px vaut environ 0,5 m au fond du terrain). Sans lissage, la **distance parcourue est surestimée de moitié (154 % de celle des annotations)**.

**Choix** : médiane glissante (retire les sauts isolés) puis moyenne glissante (retire le tremblement) sur 5 images, avec prolongement par symétrie aux bords, et coupure aux trous. **Distance ramenée à 101 %**, erreur de position inchangée ; vitesse mesurée sur 0,5 s.

**Écarté** : une coupe sur vitesse impossible pour détecter les échanges d'identifiant. Mesuré : les échanges se font à une vitesse médiane de 3,7 m/s (indiscernable d'une course normale), alors que le bruit brut atteint 25 m/s sur une image.

## 7. Essais écartés pour l'identité des joueurs

L'IDF1 reste bas (0,70 à 0,79) sur trois extraits à actions groupées. On a testé trois idées, **chacune mesurée, chacune rejetée** :

**7.1 Détecter les échanges entre coéquipiers par continuité de mouvement (4.5).** Idée : si deux coéquipiers se croisent, vérifier si inverser leurs identités rend les trajectoires plus lisses. Résultat : IDF1 moyen 0,8539 → 0,8543, un extrait dégradé. **Pourquoi** : presque tous les « changements d'identité » sont des bascules brèves au contact (boîtes qui se chevauchent), pas des échanges durables ; sur 34 contacts d'un extrait, aucun n'était jugé échange. Code retiré.

**7.2 Re-ID par l'apparence : faisabilité (4.7).** Question : un modèle d'apparence sépare-t-il deux coéquipiers à environ 42 px de haut ? Protocole : retrouver un joueur parmi ses 11 coéquipiers (hasard : 9 %), sur un match jamais vu.

| Modèle | Rang 1 (prototype de 10 s) |
|---|---|
| Histogramme de couleur | 38 % |
| DINOv2-small, sans entraînement | 35 % |
| **ResNet18 sans poids pré-entraînés, entraîné sur 3 autres matchs** | **76 %** (54 % sur un seul crop) |
| même, 118575 seul | 58 % |

Un modèle généraliste ne suffit pas, un modèle **entraîné sur du football** oui (critère ≥ 60 % atteint). Contrôle : 128057 et 128058 sont deux fenêtres du même match (mêmes maillots, côtés inversés) ; l'ajouter à l'entraînement ne change rien (74 %).

**7.3 Re-ID sur les vraies pistes : coupe et recollage (4.8).** Sur le pire extrait (128058, 2:00) :

| Variante | IDF1 |
|---|---|
| Correction actuelle (couleur + mouvement) | 0,6952 |
| Recollage par apparence seul | 0,6858 |
| Coupe par apparence + recollage (4 seuils) | 0,648 à 0,688 |
| **Coupes parfaites** (oracle) + recollage par apparence | 0,686 |
| Recollage parfait des liens admissibles | 0,800 |

**Pourquoi ça ne marche pas** : la détection d'un changement d'identité est bonne (AUC 0,93), mais le recollage ne suit pas, même avec des coupes parfaites. L'apparence discrimine mal les morceaux candidats entre eux (AUC 0,75 : 60 vrais candidats contre 188 faux, tous des coéquipiers proches) et 20 % des vraies liaisons sont refusées par les garde-fous (écart > 3 s, chevauchement, distance). Le plafond d'un traitement après coup est de 0,80 sur cet extrait. **Décision : on accepte cette limite pour la version 1** (IDF1 moyen 0,887) ; la piste restante, plus lourde, est d'associer par apparence pendant le suivi.

## 8. Module A : clips par joueur

- **Alignement des annotations d'actions** (SoccerTrack v2 `bas/`) sur nos clips de 4 minutes : les actions sont numérotées dans la vidéo d'une mi-temps ; on retrouve la position du clip avec le ballon et les joueurs. Écart médian de 1,7 à 2,5 m pour le bon décalage, contre au moins 3,3 m pour le suivant, sur les 6 matchs (sans retournement d'axe).
- **A2** : un montage ffmpeg par joueur (fenêtres de 2,5 s avant et après chaque action, fusionnées pour un même joueur). Trois modes : `panorama` (coupe brute), `surligne`, `recadre` (une vue de 960×540 px qui suit le joueur, avec ellipse et numéro). **Pourquoi le recadrage** : dans un panorama de 4096 px, les 22 joueurs sont minuscules et rien n'indique lequel est concerné.
- **A3** : un fichier JSON pour fusionner des identifiants et nommer les joueurs.
- **Critère A (≥ 80 % des actions avec le bon joueur)** : **79,2 %** sur 125 actions (83,2 % à ±0,5 s), avec les actions annotées comme source provisoire (le produit n'a pas encore son propre ballon). Les échecs tombent sur 118575, 118576 (0:00) et 128058 (2:00), les mêmes extraits que l'IDF1 bas.

## 9. Le ballon : le point dur

Sans ballon détecté, pas de possession ni d'actions : le module A utilise donc les annotations en attendant. Le ballon fait **environ 10 px de haut** dans le panorama.

| Essai | Résultat (117093, 100 actions) |
|---|---|
| **RF-DETR générique** (classe COCO « ballon de sport », tuiles) | à moins de 3 m : 27 % (≈ 1 fausse détection par image) ; 40 % avec 22 fausses détections par image |
| **Suivi temporel** (programmation dynamique sur les candidats, vitesse maximale) | **aucun gain** : 13 à 22 % à 3 m, comme le meilleur candidat seul |
| **RF-DETR affiné sur TeamTrack** (football, caméra fisheye fixe, 10 époques sur GPU T4, 35 min) | 30 % à 3 m et 50 % à 6 m (confiance ≥ 0,2, 1,4 fausse détection par image) ; à bas seuil, 35 % / 63 % avec **5,5** fausses détections par image au lieu de 22 |

**Ce que ça montre.**
- Le suivi temporel ne sert à rien tant qu'il y a environ 20 candidats par image : des chaînes de fausses détections respectent toujours la vitesse maximale. Le bon ballon est souvent parmi les candidats (72 % à 6 m) mais mal classé.
- L'affinage **réduit les fausses détections** mais **ne fait pas monter le rappel** au-delà du générique. Raisons probables : peu de clips d'entraînement (1 189 ballons), un **changement de domaine** (fisheye 8K d'un autre stade contre notre panorama), des étiquettes estimées quand le ballon est caché, et une validation faite sur un clip aussi présent à l'entraînement (donc trop optimiste : F1 0,75 et rappel 0,62 en validation interne, contre 30 % réel à 3 m sur nos actions).
- **Précaution sur la mesure** : la position annotée du ballon n'est précise qu'à environ 2 m ; on ne peut pas mesurer finement en dessous de 3 m.

**Pistes**, dans l'ordre : soustraction du fond (la caméra est fixe : on ne garde que ce qui bouge, ce qui élimine ballons de réserve, plots et taches), un modèle multi-images de type TrackNet (licence à vérifier), davantage de clips d'entraînement et des images de ballon annotées sur notre propre caméra.

## 10. Exécuter sur Kaggle : ce qui a marché et pourquoi

Les traitements lourds (comparaison des détecteurs, entraînement) tournent sur un GPU Kaggle (Tesla T4), avec le **même code** que sur le Mac.

**Méthode retenue : le Mac envoie le code dans un dataset privé (`git archive` du commit poussé, plus `SOURCE.json` : dépôt, commit, arbre propre) ; le notebook le copie, installe les mêmes versions et écrit des résultats légers.** Lancement par l'outil `kaggle` en ligne de commande.

**Pourquoi pas plus simple ?** Trois impasses constatées le 5 décembre :
- un notebook lancé par `kaggle kernels push` **ne peut pas lire les secrets** Kaggle (donc pas de clonage GitHub privé) ;
- un notebook lancé par le serveur MCP Kaggle lit les secrets mais **ses données d'entrée ne sont pas attachées** ;
- Kaggle **aplatit** le contenu d'un dataset à dossier unique : le notebook cherche donc le code où qu'il soit.

Conséquence : **aucun secret ni clonage GitHub sur Kaggle**, et le commit exact est tracé.

**Limites vécues** : file d'attente des T4 de quelques minutes à plus de 10 heures ; au plus 2 sessions GPU ; Kaggle fournit Python 3.13 (nos tests passent) ; le calcul CUDA donne des mesures légèrement différentes du calcul MPS du Mac (6 mesures hors tolérance sur la même référence), donc **la référence de non-régression n'est valable que sur le Mac**.

## 11. Licences et règles de travail

- **Aucune dépendance AGPL, GPL liée au code, « non commercial » ou « recherche seulement » dans le produit.** Toute bibliothèque, modèle ou jeu de données est d'abord inscrit dans [`docs/09`](09-licences.md), avec un **journal des ressources réellement utilisées** (preuve de provenance).
- **YOLO** : contrôle qualité seulement, jamais source d'étiquettes ni de modèles ([`docs/12`](12-controle-qualite-yolo.md)).
- **SoccerNet** exclu du produit (NDA de recherche) ; **tailles RF-DETR XL et 2XL** exclues (autre licence).
- **Re-ID** : poids du zoo OSNet écartés (entraînés sur des jeux à conditions de recherche) ; on a entraîné un ResNet18 **sans poids pré-entraînés** sur des données CC BY 4.0.
- **Données de test** : CC BY 4.0, citées dans [`CREDITS.md`](../CREDITS.md). Aucune vidéo de client sur un service tiers non européen.
- **Pas de sur-réglage** : un seuil se règle sur les extraits de référence et se valide sur des extraits jamais utilisés.

## 12. Limites actuelles et suite

| Sujet | État |
|---|---|
| Équipes et suivi | IDF1 moyen 0,887 ; **0,70 à 0,79 sur les trois extraits les plus denses** |
| Ballon, possession, actions | **Non résolu** : le produit n'a pas encore ses propres actions |
| Module B (mini-carte, bloc, physique, rapport) | À faire ; possible sans ballon |
| Calibration | Points clés fournis par le jeu de données ; automatique à faire |
| Autre caméra (téléphone, TV) | Non testé |

Suite prévue : soustraction du fond et modèle multi-images pour le ballon ; module B (mini-carte, bloc, physique) en parallèle ; puis possession et actions détectées.

## 13. Reproduire

```bash
git clone https://github.com/oumastmd/score-foot.git && cd score-foot
python3.12 -m venv .venv && .venv/bin/pip install -e ".[detection,recherche,dev]"
.venv/bin/hf auth login && .venv/bin/scorefoot telecharger     # données de test (accès restreint, conditions à accepter)
.venv/bin/pytest && .venv/bin/pytest -m regression              # 118 tests + non-régression vidéo
.venv/bin/scorefoot campagne --ou local --rapide                # vérification en quelques minutes
```

Scripts de recherche (hors du paquet, un par expérience) : [`scripts/`](../scripts/) — `comparer_detecteurs.py`, `comparer_trackers.py`, `valider_variantes.py`, `diagnostic_*.py`, `essai_reid*.py`, `essai_ballon*.py`, `critere_a.py`.
