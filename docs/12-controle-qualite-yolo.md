# Contrôle qualité croisé avec YOLO (outil interne)

Décision du 5 décembre 2026. **Le produit reste 100 % RF-DETR + C-BIoU (Apache 2.0).** YOLO n'est ni affiné, ni intégré au produit. La plus grande version disponible (YOLO11x) sert uniquement d'**outil interne de contrôle qualité** : un deuxième avis qui signale où regarder.

## Règles (non négociables)

1. **YOLO signale, il ne produit rien.** Ses détections servent seulement à repérer des **désaccords** entre notre modèle, YOLO et les annotations humaines. Elles ne sont **jamais** copiées dans nos annotations, nos données d'entraînement ou nos modèles.
2. **La correction vient d'un humain ou des annotations d'origine.** Chaque alerte est vérifiée à l'œil (vidéo, planche de vignettes). Une correction est saisie à la main dans un fichier de corrections, avec la personne et la date, jamais remplie automatiquement à partir de YOLO.
3. **Aucun entraînement sur les sorties de YOLO** (pas de pseudo-étiquettes, pas de distillation). Le seul effet de YOLO sur l'entraînement est indirect : il aide à **choisir** quelles images (déjà annotées par des humains) méritent d'être revues ou ajoutées en priorité.
4. **Usage interne, sur nos machines** (Mac, notebooks Kaggle privés). Jamais dans un service accessible à des clients, jamais distribué.
5. **Séparation du code** : l'outil vit dans `scripts/qualite/`, hors du paquet `scorefoot`. Ses sorties vont dans `data/qualite/` (non versionné). Le paquet du produit n'importe jamais ce code.
6. **Traçabilité** : chaque passage est noté dans le journal des ressources ([09-licences.md](09-licences.md)), avec les poids utilisés.

## Pourquoi ces règles

- **AGPL-3.0** : la licence autorise l'usage privé ; ses obligations (publier le code) s'appliquent quand on **distribue** le logiciel ou qu'on le fait utiliser **à distance** par d'autres (règles 4 et 5).
- **Position d'Ultralytics** : elle considère que les modèles entraînés avec son code, ou affinés à partir de ses poids, sont couverts par l'AGPL, et elle demande une licence Enterprise même pour certains outils internes. Utiliser des sorties de YOLO comme étiquettes d'entraînement serait une zone grise : d'où les règles 1 à 3, qui gardent YOLO **à l'extérieur** de tout ce qui finit dans le produit.
- Ce n'est pas un avis juridique : à faire valider par un juriste avant le lancement commercial, comme le reste du registre des licences.

## Ce que l'outil signale

Sur des images annotées (SoccerTrack v2), en ne gardant que les personnes sur le terrain :

| Alerte | Signification | Usage |
|---|---|---|
| **A. Angle mort de notre modèle** | Joueur annoté, trouvé par YOLO, manqué par RF-DETR | Images à ajouter en priorité à l'entraînement (avec leurs annotations **humaines**) |
| **B. Manqué par les deux** | Joueur annoté, trouvé par aucun détecteur | Cas difficile (masqué, flou) ou annotation à vérifier |
| **C. Vu par les deux, absent des annotations** | Personne détectée par RF-DETR et par YOLO, sans annotation | Souvent un arbitre (non annoté dans `boxes.parquet`), sinon une annotation manquante à vérifier |
| **D. Détection isolée de notre modèle** | Vu seulement par RF-DETR, sans annotation ni accord de YOLO | Probable fausse détection de notre modèle |

Sorties : un tableau des alertes (CSV), des planches de vignettes par type d'alerte pour la revue humaine, un résumé chiffré, et un fichier de corrections vide à remplir à la main.
