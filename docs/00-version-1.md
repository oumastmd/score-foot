# Version 1 : fonctionnalités

Ce fichier fixe **ce qu'on construit dans la version 1** et ce qu'on laisse pour plus tard. Toute nouvelle tâche doit correspondre à une ligne de ce fichier ; sinon, on l'ajoute ici d'abord.

## Objectif de la version 1

Un **outil local** (scripts Python sur Mac) qui prend la vidéo d'un match filmé en **caméra tactique fixe** et produit deux choses à partir du même suivi des joueurs :

1. **Clips par joueur** : un montage de toutes les actions avec le ballon de chaque joueur.
2. **Analyse tactique** : une vue de dessus du match, la structure de chaque équipe et un rapport de match.

Pas de site web, pas de compte, pas de paiement : la version 1 sert à prouver que le pipeline marche sur de vrais matchs.

## Socle commun

| # | Fonctionnalité | Sortie | État |
|---|---|---|---|
| S1 | Calibration du terrain (pixels → mètres) | conversion pixels ↔ mètres | ⚠️ Avec les points clés fournis par le dataset. À faire : points cliqués par l'utilisateur |
| S2 | Détection et suivi des joueurs | `trajectoires.parquet`, vidéo annotée | ✅ [etapes/suivi.py](../src/scorefoot/etapes/suivi.py), avec YOLO11 par défaut (AGPL-3.0, interdit dans le produit). RF-DETR (Apache 2.0) disponible, pas encore au niveau sur tous les extraits : voir [07-analyse-video-test.md](07-analyse-video-test.md) |
| S3 | Équipes, gardiens et arbitres par la couleur des maillots | `equipes.parquet` | ⚠️ [equipes/classement.py](../src/scorefoot/equipes/classement.py) : juste sur le clip 117093, échoue sur 2 matchs sur 3 (voir plus bas) |
| S4 | Correction du suivi par la couleur (découpe aux échanges, recollage) | `trajectoires_corrigees.parquet` | ⚠️ [suivi/correction.py](../src/scorefoot/suivi/correction.py) : dépend de S3 |
| S5 | Détection et suivi du ballon | trajectoire du ballon en mètres | ⚠️ Essai du 7 déc. 2026 (`scripts/essai_ballon.py`) : RF-DETR sans réentraînement (classe COCO « sports ball », tuiles de 1088 px) trouve le ballon à moins de 3 m de sa position annotée dans 27 % des actions de 117093 avec environ 1 fausse détection par image (confiance ≥ 0,2), 40 % avec 22 fausses détections par image (≥ 0,05) : **insuffisant seul** (cible 80 %). Ballon de 10 px de haut. Suivi temporel des candidats essayé : aucun gain (13 à 22 % à 3 m, 4.12). Détecteur affiné sur TeamTrack (4.13, 21 déc.) : mêmes 27 à 30 % à 3 m, mais 4 fois moins de fausses détections à bas seuil. **Le ballon reste le point dur** : prochaines pistes, soustraction du fond (caméra fixe) et modèle multi-images (TrackNet), plus de données |
| S6 | Possession : qui a le ballon, image par image | séquences de possession | ❌ À faire |
| S7 | Lancement en une commande sur une vidéo | dossier de sorties complet | ✅ `scorefoot pipeline` enchaîne S2 à S4 ; `scorefoot regression` sur les extraits de référence |

## Module A : clips par joueur

| # | Fonctionnalité | Sortie | État |
|---|---|---|---|
| A1 | Découpe des actions : de 2 à 3 s avant la réception jusqu'à la passe, au tir ou à la perte, plus 2 à 3 s | liste des actions (joueur, début, fin, type) | ⚠️ Fenêtres et fusion faites ([clips/montage.py](../src/scorefoot/clips/montage.py), 2,5 s avant et après) à partir d'une liste d'actions ; **source provisoire** = actions annotées de SoccerTrack v2. Les actions détectées dépendent de S5 et S6 |
| A2 | Montage d'une vidéo par joueur (ffmpeg) | un `.mp4` par identifiant de joueur | ✅ `scorefoot clips` ([clips/produire.py](../src/scorefoot/clips/produire.py), [rendu.py](../src/scorefoot/clips/rendu.py)) : trois modes (`panorama`, `surligne`, `recadre` par défaut, vue de 960 × 540 px qui suit le joueur, ellipse et numéro) ; 16 actions → 10 montages sur 117093. **Reste** : les actions viennent des annotations (S5 et S6 absents) |
| A3 | Correction manuelle simple : fusionner deux identifiants qui sont le même joueur, donner un nom | fichier de correspondance | ✅ [clips/correspondance.py](../src/scorefoot/clips/correspondance.py) : JSON `{"fusions": [[3, 17]], "noms": {"3": "Ali"}}`, testé |

## Module B : analyse tactique

| # | Fonctionnalité | Sortie | État |
|---|---|---|---|
| B1 | Mini-carte : vue de dessus du terrain avec les joueurs et le ballon, synchronisée avec la vidéo | vidéo ou incrustation | ❌ À faire (possible dès maintenant sans le ballon) |
| B2 | Formation réelle de chaque équipe, avec et sans ballon (4-4-2, 4-3-3...) | formation par phase | ❌ À faire |
| B3 | Bloc : hauteur, largeur, compacité, distance entre les lignes | courbes dans le temps | ❌ À faire (possible dès maintenant) |
| B4 | Pressing : nombre de joueurs autour du porteur, temps de réaction à la perte | indicateurs par séquence | ❌ À faire (dépend de S6) |
| B5 | Physique par joueur : distance, vitesse max, sprints, heatmap | tableau et images | ❌ À faire (possible dès maintenant) |
| B6 | Rapport de match d'une page (HTML ou PDF) qui regroupe B2 à B5 | `rapport.html` | ❌ À faire |

## Critères de réussite de la version 1

Mesurés sur les extraits de validation SoccerTrack v2 (voir [07-analyse-video-test.md](07-analyse-video-test.md)) :

- équipes, gardiens et arbitres corrects sur **tous** les extraits de validation ;
- IDF1 du suivi corrigé d'au moins **0,90** sur chaque extrait ;
- ballon localisé sur au moins **80 %** des images où il est en jeu ;
- clips : au moins **80 %** des actions des annotations `bas/` retrouvées avec le bon joueur (mesure : `scripts/critere_a.py`, **79,2 % le 7 déc. 2026** sur 9 extraits, 83,2 % à ±0,5 s ; échecs sur 118575, 118576:0 et 128058:120, les mêmes extraits que l'IDF1 bas) ;
- un match complet de 45 minutes traité sans intervention, en moins de 3 heures sur le Mac.

## Ordre de travail

0. **Refonte du code** selon [10-plan-refonte.md](10-plan-refonte.md) : filet de non-régression, paquet propre, tests, remplacement d'Ultralytics (AGPL) par un détecteur Apache 2.0.
1. **Fiabiliser S3** sur les 5 extraits de validation (phase 4 de la refonte : c'est la base de tout le reste).
2. B1, B3 et B5, qui n'ont pas besoin du ballon.
3. S5 puis S6 (ballon et possession).
4. A1, A2 et A3 (clips).
5. B2, B4 et B6 (formation, pressing, rapport).
6. S1 sans points clés fournis, puis test sur une vidéo filmée au téléphone.

## État de la validation (4 décembre 2026)

Chaîne S2 → S4 sur 30 s par extrait (`scorefoot regression`). « Par équipe » : joueurs de champ + gardien présents sur une image type ; il en faut 10 + 1.

| Extrait | Équipe A | Équipe B | Arbitres par image | IDF1 avant → après |
|---|---|---|---|---|
| 117093, 0:00 | 10 + 1 | 10 + 1 | 1 | 0,86 → 0,99 |
| 117093, 2:00 | 9 + 1 | 9 + 1 | 2 | 0,70 → 0,87 |
| 118575, 0:00 | 7 + 1 | 8 + 1 | 5 | 0,70 → 0,77 |
| 128057, 0:00 | 6 + 1 | 9 + 2 | 7 | 0,88 → 0,78 |
| 132877, 0:00 | 10 + 1 | 11 + 1 | 1 | 0,92 → 0,96 |

Sur 118575 et 128057, des joueurs sont classés comme arbitres puis retirés : la correction **dégrade** alors le suivi sur 128057. C'est la première chose à corriger.

## Hors version 1 (plus tard)

- **Version SaaS** : upload, file de tâches, suppression automatique, CGU, RGPD et CNDP. Voir [plus-tard/juridique.md](plus-tard/juridique.md) et [plus-tard/couts.md](plus-tard/couts.md).
- **Cascade de vérification par LLM** (Claude Haiku 5.5 puis Opus 5.5) sur les clips douteux.
- **Numéros par OCR et Re-ID** pour reconnaître un joueur sur tout un match.
- **Vidéo TV** (changements de plan, ralentis, zooms).
- Détection des événements fins (types de passe, duels) et modèles de valeur (xG, xT).
- Commentaire tactique écrit par un LLM en français, en arabe ou en darija.
