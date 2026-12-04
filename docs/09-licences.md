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
| **SoccerTrack v2** | CC BY 4.0 | ✅ Oui, en citant les auteurs | Notre jeu de test principal. Contient joueurs, gardiens, arbitres, équipes, numéros (`gsr/`) et actions (`bas/`) |
| SoccerNet | NDA, recherche uniquement | ❌ Non | Jamais dans le produit |
| Roboflow Universe (football) | Variable selon l'auteur, souvent CC BY 4.0 | ✅ Seulement si CC BY 4.0 ou plus permissif | Vérifier la licence de **chaque** dataset |
| COCO (poids pré-entraînés des détecteurs) | Annotations CC BY 4.0, images Flickr sous licences diverses | ✅ Usage courant dans l'industrie | Point de départ standard, à affiner sur nos données |
| Nos propres vidéos | Nous appartiennent, avec accord du club et des parents | ✅ Oui | La meilleure source à terme |
| Vidéos des clients | Leur appartiennent | ❌ Jamais d'entraînement | Décision du projet (RGPD) |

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
