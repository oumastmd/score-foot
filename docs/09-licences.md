# Licences des outils et des données

Règle du projet : **le produit doit pouvoir être commercial et fermé**. Aucune dépendance du produit ne doit imposer de publier notre code (licences AGPL, GPL liée au code, « non commercial », NDA de recherche).

Vérifié le 4 décembre 2026 sur PyPI et les pages officielles. Ce n'est pas un avis juridique : relire chaque fichier `LICENSE` avant le lancement commercial, et faire valider par un juriste.

## ⚠️ Problème actuel : Ultralytics YOLO est en AGPL-3.0

Le prototype utilise `ultralytics` (YOLO11) pour la détection. Selon Ultralytics, la licence **AGPL-3.0** couvre le code **et les modèles entraînés avec**, y compris les modèles affinés sur nos données. Un service SaaS fermé qui l'utilise doit soit publier **tout** son code source, soit acheter une **licence Enterprise** (prix sur devis). Ultralytics cite explicitement les « plateformes SaaS, API ou systèmes cloud qui utilisent YOLO en arrière-plan ».

**Décision :** Ultralytics reste autorisé pour la recherche locale, le temps de le remplacer. **Il ne doit pas entrer dans le produit.** On le remplace par un détecteur sous Apache 2.0 (voir le plan dans [10-plan-refonte.md](10-plan-refonte.md)).

## Registre

| Composant | Usage | Licence | Produit commercial | Remarques |
|---|---|---|---|---|
| `ultralytics` (YOLO11) | Détection (prototype actuel) | AGPL-3.0 | ❌ Non, sauf licence Enterprise | À remplacer |
| **RF-DETR** (`rfdetr`, Roboflow) | Détection, candidat n°1 | Apache 2.0 (tailles Nano à Large) | ✅ Oui | Les tailles XL et 2XL sont sous une autre licence (Platform Model License) : **ne pas les utiliser**. Python ≥ 3.10 |
| **D-FINE**, **DEIM** | Détection, candidats n°2 | Apache 2.0 | ✅ Oui | Vérifier le `LICENSE` des dépôts officiels et des poids |
| `supervision` (Roboflow) | Boîtes, annotations vidéo, outils | MIT | ✅ Oui | Son `ByteTrack` est déprécié (retiré en 0.30). Python ≥ 3.10 pour les versions récentes |
| **`trackers`** (Roboflow) | Suivi : SORT, ByteTrack, OC-SORT, BoT-SORT | Apache 2.0 | ✅ Oui | Remplaçant du ByteTrack de `supervision`. Python ≥ 3.10 |
| `boxmot` (StrongSORT, Deep OC-SORT...) | Suivi avec Re-ID | AGPL-3.0 | ❌ Non | Proposé par l'autre agent : **à éviter** |
| `torchreid` (OSNet) | Re-ID par l'apparence | MIT (code) | ✅ Probable | Vérifier la licence des **poids** pré-entraînés : ils sont entraînés sur des datasets de personnes à usage souvent académique. Plus sûr : réentraîner sur nos données |
| `sahi` | Inférence par tuiles (petits objets) | MIT | ✅ Oui | Python ≥ 3.10 |
| PaddleOCR | OCR des numéros (plus tard) | Apache 2.0 | ✅ Oui | Vérifier l'arbre des dépendances |
| PARSeq | OCR des numéros (alternative) | Apache 2.0 (en majorité) | ✅ Oui | |
| PyTorch, torchvision | Calcul | BSD | ✅ Oui | |
| OpenCV (`opencv-python`) | Lecture vidéo, images | Apache 2.0 | ✅ Oui | |
| numpy, pandas, scipy, pyarrow | Calcul, données | BSD / Apache 2.0 | ✅ Oui | |
| `imageio-ffmpeg` (binaire ffmpeg) | Écriture vidéo | Paquet BSD, binaire ffmpeg probablement **GPL** (avec libx264) | ✅ Sur nos serveurs | La GPL ne s'applique qu'en cas de **distribution**. Utiliser ffmpeg sur nos serveurs est permis. Si un jour on distribue un logiciel (application de bureau), il faudra un ffmpeg LGPL sans libx264 (par exemple avec OpenH264) |
| `huggingface_hub` | Téléchargement des datasets | Apache 2.0 | ✅ Oui | Outil de développement |
| PnLCalib, Sportlight (calibration) | Calibration automatique (plus tard) | Article CC BY 4.0, **code non vérifié** | ❓ | Lire le `LICENSE` des dépôts avant usage |

## Données d'entraînement et de test

| Données | Licence | Entraîner un modèle du produit | Remarques |
|---|---|---|---|
| **SoccerTrack v2** | CC BY 4.0 (vidéos et annotations), MIT (code) | ✅ Oui, en citant les auteurs | Notre jeu de test principal. Contient joueurs, gardiens, arbitres, équipes, numéros (`gsr/`) et actions (`bas/`). Vérifié le 4 décembre 2026 dans [LICENSE-DATA](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA) : usage commercial autorisé, sans restriction supplémentaire. Le dépôt officiel et le miroir `trackbench/soccertrack_v2` affichent tous les deux CC BY 4.0, et l'accès restreint n'ajoute aucune condition. Matchs universitaires filmés avec l'accord d'un comité d'éthique et le consentement des joueurs, sans noms. Obligations : citer les auteurs, donner le lien vers la licence, indiquer nos modifications. Ne pas utiliser ces images dans notre marketing |
| SoccerNet | NDA, recherche uniquement | ❌ Non | Jamais dans le produit |
| Roboflow Universe (football) | Variable selon l'auteur, souvent CC BY 4.0 | ✅ Seulement si CC BY 4.0 ou plus permissif | Vérifier la licence de **chaque** dataset |
| COCO (poids pré-entraînés des détecteurs) | Annotations CC BY 4.0, images Flickr sous licences diverses | ✅ Usage courant dans l'industrie | Point de départ standard, à affiner sur nos données |
| Nos propres vidéos | Nous appartiennent, avec accord du club et des parents | ✅ Oui | La meilleure source à terme |
| Vidéos des clients | Leur appartiennent | ❌ Jamais d'entraînement | Décision du projet (RGPD) |

## Journal des ressources réellement utilisées

Ce journal liste **tout ce que le projet a téléchargé ou utilisé**, avec la date et l'usage. Il sert de preuve de provenance (investisseurs, clients, juriste). **Toute nouvelle ressource y est ajoutée le jour où elle est utilisée.**

### Constat au 4 décembre 2026

- **Données** : le projet n'a utilisé que des **données publiques sous licence ouverte CC BY 4.0** (SoccerTrack v2). Cette licence autorise l'usage commercial et l'entraînement de modèles, sans restriction supplémentaire. **Seule obligation : citer les auteurs**, ce que fait [CREDITS.md](../CREDITS.md).
- **Aucune donnée sous NDA, « recherche uniquement » ou sans licence n'a été téléchargée.** SoccerNet est installé comme bibliothèque, mais son NDA n'a pas été accepté et aucune de ses vidéos n'a été téléchargée.
- **Aucune vidéo de client ni vidéo YouTube** n'a été utilisée.
- **Une seule réserve, côté modèles** : le prototype de recherche utilise les poids YOLO11 d'Ultralytics, sous AGPL-3.0. Ils doivent être remplacés avant tout usage commercial (phase 3 de [10-plan-refonte.md](10-plan-refonte.md)). Aucun modèle n'a encore été entraîné ou affiné par nous.

### Données

| Date | Ressource | Fichiers | Source | Licence | Usage | Obligation |
|---|---|---|---|---|---|---|
| 3 déc. 2026 | SoccerTrack v2 (miroir) | `videos/117093.mp4`, `annotations/boxes.parquet`, `sequences.parquet` | [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2), public | CC BY 4.0 | Tests et mesure de précision | Citation |
| 3 déc. 2026 | SoccerTrack v2 (dépôt officiel) | Match 117093 : actions (`bas/`), ballon (`ball/`), calibration (`raw/` : points clés, homographie, décalages, paramètres de caméra), `README.md` | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), accès restreint à validation automatique, sans condition ajoutée | CC BY 4.0 | Calibration et mesure de précision | Citation |
| 4 déc. 2026 | SoccerTrack v2 (miroir) | `videos/118575.mp4`, `videos/128057.mp4`, `videos/132877.mp4` | [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2), public | CC BY 4.0 | Tests de non-régression | Citation |
| 4 déc. 2026 | SoccerTrack v2 (dépôt officiel) | Points clés des matchs 118575, 128057, 132877 | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | CC BY 4.0 | Calibration des tests de non-régression | Citation |
| 5 déc. 2026 | SoccerTrack v2 (miroir) | `videos/118576.mp4`, `videos/128058.mp4` | [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2), public | CC BY 4.0 | Validation sur des extraits jamais utilisés pour régler (phase 4.4) | Citation (CREDITS.md) |
| 5 déc. 2026 | SoccerTrack v2 (dépôt officiel) | Points clés des matchs 118576, 128058 | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | CC BY 4.0 | Calibration des extraits de validation | Citation (CREDITS.md) |

Les empreintes SHA-256 des fichiers de test sont dans [tests/regression/donnees.json](../tests/regression/donnees.json).

### Données envoyées vers des services externes

| Date | Quoi | Où | Visibilité | Licence et obligations |
|---|---|---|---|---|
| 4 déc. 2026 | Banc d'essai des détecteurs : 50 images JPEG extraites de 5 extraits SoccerTrack v2, leurs boîtes annotées, la calibration de 4 matchs, et notre code de détection (`src/scorefoot`, `configs`) | Kaggle, dataset `score-foot-banc-detecteurs` | **Privé** (compte du projet) | SoccerTrack v2 : CC BY 4.0, redistribution autorisée ; citation et mention des modifications dans la description du dataset. Notre code : privé |
| 5 déc. 2026 | Campagnes (voir `docs/13-kaggle.md`) : code du dépôt (cloné depuis GitHub par le notebook au commit exact, avec un jeton en lecture seule rangé dans les secrets Kaggle, ou dataset `score-foot-code`), calibration de 4 matchs (dataset `score-foot-points-cles`). Les vidéos et annotations publiques sont téléchargées par Kaggle lui-même depuis Hugging Face (notebook `score-foot-donnees`) | Kaggle | **Privé** | SoccerTrack v2 : CC BY 4.0, citation dans la description du dataset ; code : propriétaire, non publié |

Jamais de vidéos de clients sur Kaggle ni sur aucun service tiers non européen.

### Modèles pré-entraînés

| Date | Modèle | Source | Licence | Usage | Statut |
|---|---|---|---|---|---|
| 3 déc. 2026 | `yolo11s.pt`, `yolo11m.pt` (pré-entraînés sur COCO) | Ultralytics (téléchargement automatique) | AGPL-3.0 | Prototype de recherche : détection des joueurs | ⚠️ À remplacer avant tout usage commercial |
| 4 déc. 2026 | `rf-detr-medium.pth` (405 Mo, SHA-256 `749ff607…`), pré-entraîné sur COCO | Roboflow, téléchargement automatique par `rfdetr` dans `~/.cache/roboflow/models/` | Apache 2.0 (taille Medium) | Phase 3 : détecteur du produit (candidat retenu) | ✅ |
| 5 déc. 2026 | `yolo11x.pt` (115 Mo, SHA-256 `7bc158aa…`), pré-entraîné sur COCO | Ultralytics (GitHub) | AGPL-3.0 | **Contrôle qualité interne uniquement** ([12-controle-qualite-yolo.md](12-controle-qualite-yolo.md)) : signale des désaccords, jamais source d'étiquettes | ⚠️ Hors produit |
| 7 déc. 2026 | `facebook/dinov2-small` (Hugging Face), embeddings d'apparence | Meta (Hugging Face) | Apache 2.0 | Essai local de faisabilité du Re-ID sur 128058:120 : mesure seulement, rien dans le produit |
| 7 déc. 2026 | SoccerTrack v2 (dépôt officiel) : `bas/<match>/..._12_class_events.json` (actions), `mot/<match>.txt` (suivi de référence), `ball/<match>_{1st,2nd}_ball.npz` (ballon), `raw/<match>/..._player_nodes.csv` et `..._padding_info.csv` (6 matchs, 40 Mo) | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) (accès restreint, accepté par l'utilisateur) | CC BY 4.0 | Alignement des actions sur nos clips et critère A (module A) : mesure seulement, rien dans le produit |
| 7 déc. 2026 | TeamTrack, un clip football côté fisheye : `soccer_side/train/F_20200220_1_0060_0090` (`gt.txt` 0,56 Mo, `img1.mp4` 14,5 Mo, `seqinfo.ini`) | [Kaggle atomscott/teamtrack](https://www.kaggle.com/datasets/atomscott/teamtrack) | MIT (fiche Kaggle) ; site du jeu en CC BY-SA 4.0 : **à clarifier** | Vérification que le ballon est annoté (oui, piste 22) : mesure seulement, rien dans le produit ni dans un modèle |
| 8 déc. 2026 | Entraînement d'un détecteur de ballon : RF-DETR Medium (poids COCO, Apache 2.0) affiné sur les clips `soccer_side/train` de TeamTrack, sur GPU Kaggle T4 ; installation de `rfdetr[train]==1.13.0` (pytorch-lightning, torchmetrics, pycocotools, peft, accelerate… : licences permissives à confirmer paquet par paquet), seulement dans `.venv-entrainement` et sur Kaggle, jamais dans l'environnement du produit | Kaggle `atomscott/teamtrack` | MIT (fiche Kaggle) ; site du jeu CC BY-SA 4.0 : **à clarifier** | Essai de recherche ; les poids obtenus (134 Mo) ne sont pas distribués et ne vont pas dans le produit tant que la licence des données n'est pas clarifiée |
| 4 déc. 2026 | `rf-detr-large-2026.pth` (136 Mo, SHA-256 `0f4e20e1…`), pré-entraîné sur COCO | Roboflow, idem | Apache 2.0 (taille Large) | Phase 3 : comparaison | ✅ Non retenu (pas meilleur que Medium) |

### Bibliothèques installées

Depuis le 4 décembre 2026 : Python 3.12, dépendances épinglées dans [pyproject.toml](../pyproject.toml), mêmes versions qu'avant.

| Bibliothèque | Version | Licence | Statut |
|---|---|---|---|
| `ultralytics` | 8.4.226 | AGPL-3.0 | ⚠️ Recherche uniquement, à remplacer |
| `torch` / `torchvision` | 2.8.0 / 0.23.0 | BSD | ✅ |
| `rfdetr` | 1.13.0 | Apache 2.0 | ✅ Détecteur du produit (ajouté le 4 décembre 2026) |
| `pydantic`, `pillow`, `requests`, `pyDeprecate` (dépendances de `rfdetr`) | 2.14.4, 13.0.0, 2.34.2, 0.9.0 | MIT, MIT-CMU, Apache 2.0, Apache 2.0 | ✅ |
| `tqdm` (dépendance de `rfdetr` et d'`ultralytics`) | 4.70.1 | MPL-2.0 et MIT | ✅ Utilisé sans modification : pas d'obligation |
| `supervision` | 0.29.1 | MIT | ✅ |
| `trackers` | 2.6.0 | Apache 2.0 | ✅ Trackers ByteTrack, OC-SORT, BoT-SORT, C-BIoU, SORT (ajouté le 4 décembre 2026) |
| `opencv-python` | 4.11.0.86 | Apache 2.0 | ✅ |
| `imageio-ffmpeg` (binaire ffmpeg inclus) | 0.6.0 | BSD-2-Clause (binaire ffmpeg : GPL probable) | ✅ Sur nos serveurs |
| `numpy`, `pandas`, `scipy` | 2.3.5, 2.3.3, 1.16.3 (numpy 1.26.4 et scipy 1.13.1 jusqu'au 4 décembre 2026) | BSD-3-Clause | ✅ |
| `pyarrow` | 21.0.0 | Apache 2.0 | ✅ |
| `huggingface_hub` | 1.8.0 | Apache 2.0 | ✅ Outil de téléchargement |
| `kaggle` (+ `six`, dépendance oubliée) | 2.2.5 (+ 1.17.0) | Apache 2.0 (+ MIT) | ✅ Outil de développement : notebooks et GPU Kaggle (ajouté le 4 décembre 2026) |
| Serveur MCP GitHub (`api.githubcopilot.com/mcp`, github/github-mcp-server) | service distant | MIT (code du serveur) | ✅ Outil de développement : lecture seule du dépôt et des Actions, jeton personnel hors du dépôt (ajouté le 5 décembre 2026) |
| `SoccerNet` | 0.2.0 | MIT (le code ; les données sont sous NDA) | Retiré le 4 décembre 2026 (inutilisé), aucune donnée téléchargée |
| `pytest`, `ruff` | 9.2.0, 0.17.6 | MIT | ✅ Outils de développement (ajoutés le 4 décembre 2026) |

### Ressources étudiées mais non utilisées

DFL Bundesliga Data Shootout, Alfheim, TeamTrack, SoccerNet (données), datasets Roboflow Universe : aucun fichier téléchargé.

## Règle pour toute nouvelle dépendance

Avant d'ajouter une bibliothèque, un modèle ou un dataset :
1. lire sa licence (code **et** poids **et** données d'entraînement des poids) ;
2. l'ajouter à ce registre ;
3. refuser AGPL, GPL liée au code Python, « non commercial », « research only », NDA.

## Sources

- [Ultralytics : licences](https://www.ultralytics.com/license) et [YOLO est-il gratuit pour un usage commercial ?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use)
- [Roboflow : licences des modèles RF-DETR](https://roboflow.com/model-licenses/rf-detr) et [RF-DETR est libre pour un usage commercial](https://blog.roboflow.com/rf-detr-is-free-to-use-commercially/)
- [DEIM (Apache 2.0)](https://github.com/Intellindust-AI-Lab/DEIM)
- [Roboflow Trackers (Apache 2.0)](https://trackers.roboflow.com/latest/)
- [BoxMOT (AGPL-3.0)](https://ossinsight.io/analyze/mikel-brostrom/boxmot)
- [SAHI (MIT)](https://github.com/obss/sahi)
- [PARSeq](https://github.com/baudm/parseq)
- [FFmpeg : licence et aspects juridiques](https://www.ffmpeg.org/legal.html)
- [PnLCalib (article)](https://arxiv.org/abs/2404.08401)

## Re-ID par l'apparence : candidats (7 décembre 2026, non intégrés)

Besoin : séparer des coéquipiers qui se croisent en groupe dense (128058:120, échanges de 10 à 15 s). Rien de ci-dessous n'est dans le produit ; tout est à vérifier avant usage.

| Option | Code | Poids | Verdict |
|---|---|---|---|
| `trackers` BoT-SORT + Re-ID (`reid`) avec encodeur OSNet | Apache 2.0 (annoncé par le journal des modifications de `trackers`) | `imagenet` (torchreid) ou `sportsmot` (OSNet ajusté sur SportsMOT, via Deep-EIoU) : licence des poids et de SportsMOT **non vérifiée** | Meilleure intégration (déjà notre bibliothèque de suivi). Poids à clarifier avant le produit |
| OSNet de `torchreid`, poids du zoo (MSMT17, Market1501, CUHK03) | MIT | MIT annoncé, mais entraînés sur des jeux de données à conditions de recherche | ❌ Pas pour le produit. Acceptable comme **instrument de mesure local** seulement |
| OSNet (code MIT) **réentraîné par nous** sur SoccerTrack v2 | MIT | Les nôtres | ✅ Licence propre (CC BY 4.0, citation obligatoire). Coût : entraînement sur GPU Kaggle ; incertitude : séparer des maillots identiques à ~50 px de haut |
| Embeddings génériques DINOv2 ou SigLIP | Apache 2.0 | Apache 2.0 | ✅ Licence propre, aucun entraînement : bon test rapide de faisabilité |
| DINOv3 | Licence Meta personnalisée | Idem | ⚠️ Usage commercial permis mais conditions (redistribution, interdits) : revue juridique avant tout usage |

Sources : [journal des modifications de `trackers`](https://trackers.roboflow.com/develop/changelog/), [poids OSNet pour `trackers`](https://huggingface.co/CondadosAI/osnet-trackers/blob/main/README.md), [SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/), [licence DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-license).
