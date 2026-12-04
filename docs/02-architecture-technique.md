# Architecture technique

Ce schéma décrit le produit complet. Dans la version 1, la cascade de vérification par LLM (étapes 4 à 6) et la suppression automatique (étape 8) sont reportées : voir [00-version-1.md](00-version-1.md).

## Principe

- Le travail image par image est fait par des **modèles de vision spécialisés**, rapides et peu coûteux.
- Un **LLM vision** (Claude) intervient seulement pour vérifier les clips douteux.
- L'**orchestration** est un pipeline déterministe : les étapes sont toujours les mêmes, donc pas besoin d'un agent qui décide.

## Schéma

```
Vidéo du match
   │
   ▼
[1] Prétraitement : détection des plans (PySceneDetect),
    suppression des ralentis et gros plans (vidéos TV)
   │
   ▼
[2] Vision sur GPU : YOLO (joueurs + ballon) → ByteTrack (suivi)
    → couleur d'équipe (K-means) → OCR des numéros → Re-ID (apparence)
   │
   ▼
[3] Moteur d'événements : possession → début et fin de chaque action
    → découpe avec marge de 2-3 secondes avant et après
   │
   ▼
[4] Score de confiance par clip
   │
   ├── confiance haute ──────────────────────► validé
   │
   └── confiance basse ─► [5] Règles + vérification croisée
                               │
                               ├── cohérent ─► validé
                               │
                               └── doute ─► [6] Claude Haiku 5.5
                                               ├── sûr ─► validé ou corrigé
                                               └── doute ─► Claude Opus 5.5
                                                     ├── sûr ─► validé ou corrigé
                                                     └── doute ─► marqué incertain
   │
   ▼
[7] Montage ffmpeg : une vidéo par joueur
   │
   ▼
[8] Suppression automatique de la vidéo source et des fichiers temporaires
```

## Détail des étapes

### 1. Prétraitement
- Vidéos TV : détecter les changements de plan et retirer les ralentis, les gros plans et les plans du public.
- Caméra tactique : souvent inutile, la vue est continue.

### 2. Vision
- **Détection** : YOLO (Ultralytics, v8 ou v11) entraîné sur des images de football (joueurs, gardiens, arbitres, ballon). Des datasets d'images annotées existent sur Roboflow Universe.
- **Suivi** : ByteTrack ou BoT-SORT, qui donnent un identifiant à chaque joueur d'une image à l'autre.
- **Équipe** : K-means sur la couleur des maillots.
- **Numéro** : OCR léger (PaddleOCR par exemple) sur un recadrage du dos du joueur, avec un vote sur plusieurs images.
- **Ré-identification (Re-ID)** : un vecteur d'apparence par joueur pour le retrouver quand il sort du champ et revient. En début de match, on construit une galerie de référence à partir des images les plus nettes de chaque joueur.
- **Composition d'équipe** (fournie par l'utilisateur) : associe chaque numéro à un nom.

### 3. Événements
- Possession : le joueur le plus proche du ballon pendant un nombre minimum d'images.
- Début de l'action : prise de possession. Fin : perte de possession (passe, tir, interception).
- Découpe avec une marge avant et après.

### 4. Score de confiance
Calculé à partir de la confiance du suivi, de l'OCR, de la détection du ballon, et de l'accord ou non entre les modèles.

### 5. Règles et vérification croisée (gratuites)
- un même numéro ne peut pas apparaître deux fois dans une équipe sur une même image ;
- pas de « téléportation » : la vitesse doit rester réaliste ;
- la couleur d'équipe doit rester stable tout au long d'un suivi ;
- le numéro doit être validé par un vote sur plusieurs images ;
- une possession doit durer un minimum ;
- si l'OCR, la Re-ID et le suivi donnent le même joueur, le clip est validé ; s'ils divergent, il passe au niveau 6.

### 6. Cascade LLM vision (environ 10 à 20 % des clips)
- On envoie à **Claude Haiku 5.5** 4 à 6 images clés **et des gros plans recadrés sur le porteur du ballon**, jamais l'image entière seule, car sur une image TV un numéro fait quelques pixels.
- Réponse en **JSON structuré** : joueur, équipe, numéro, type d'action, niveau de confiance.
- Si Haiku n'est pas sûr, on passe à **Claude Opus 5.5** avec un effort bas (`output_config.effort: "low"`).
- Si les deux restent incertains, le clip est marqué « incertain » au lieu d'être livré avec une erreur.
- Comme le traitement n'est pas en temps réel, utiliser l'**API Batch** (50 % moins chère).
- Notes sur l'API Claude, à revérifier dans la documentation au moment de coder :
  - identifiants des modèles : `claude-haiku-5-5` et `claude-opus-5-5` ;
  - sur Opus 5.5, la réflexion (« thinking ») ne peut pas être désactivée, et seul l'effort se règle ;
  - le forçage d'outil (`tool_choice` à `any` ou `tool`) renvoie une erreur 400. Utiliser plutôt les sorties structurées (`output_config.format`).

### 7. Montage
ffmpeg : découpe des clips et concaténation par joueur, avec éventuellement un titre et un horodatage.

### 8. Suppression
Suppression de la vidéo source dès la fin du traitement, et des clips après téléchargement ou au bout de 24 heures maximum.

### Module tactique
Il part des mêmes trajectoires corrigées (en mètres) et du ballon, sans passer par les clips :
- mini-carte : positions projetées sur un terrain vu de dessus ;
- bloc et formation : positions moyennes par équipe et par phase (avec ou sans ballon), regroupées en lignes ;
- pressing : joueurs adverses à moins de quelques mètres du porteur du ballon ;
- physique : distances et vitesses calculées sur les trajectoires lissées.

## Stack envisagée

| Besoin | Outil |
|---|---|
| Langage | Python |
| Détection | Ultralytics YOLO |
| Suivi, annotations, outils football | `supervision` de Roboflow (et ses exemples football dans le dépôt `roboflow/sports`) |
| OCR | PaddleOCR |
| Détection des plans | PySceneDetect |
| Montage | ffmpeg |
| File de tâches | Celery + Redis, ou AWS Step Functions |
| LLM vision | API Claude (SDK officiel `anthropic`) |

## Difficultés connues

- **Vidéo TV** : changements de plan, ralentis, zooms et joueurs hors champ cassent le suivi. La caméra tactique est beaucoup plus simple.
- **Changements d'identifiant** quand deux joueurs se croisent.
- **Numéros souvent illisibles** : flou, angle, distance.
- **Ballon petit et rapide**, donc souvent perdu par le détecteur.
- **Précision attendue sans aucune vérification** : environ 80 à 90 % de clips corrects. La cascade sert à monter au-delà de 95 %.
- Il faudra annoter à la main 2 ou 3 matchs de référence **une seule fois**, pour mesurer la vraie précision de chaque niveau.
