# Idée produit

Le projet a deux modules, construits sur le même suivi des joueurs : **les clips par joueur** et **l'analyse tactique**. Ce qui entre dans la version 1 est fixé dans [00-version-1.md](00-version-1.md).

## Module A : clips par joueur

À partir de la vidéo d'un match, produire automatiquement, pour **chaque joueur**, un montage de **toutes ses actions avec le ballon** :

- début du clip : 2 à 3 secondes avant que le joueur reçoive le ballon, pour voir la réception ;
- fin du clip : la fin de l'action (passe, tir, dribble, perte de balle), plus 2 à 3 secondes ;
- une vidéo finale par joueur.

## Module B : analyse tactique

À partir de la même vidéo, montrer **comment chaque équipe joue** :

- vue de dessus du match (mini-carte) ;
- formation réelle, avec et sans ballon ;
- bloc : hauteur, largeur, compacité, distance entre les lignes ;
- pressing et réaction à la perte de balle ;
- physique par joueur : distance, sprints, heatmap ;
- un rapport de match d'une page.

Les outils pros (Hudl, Wyscout, StatsBomb, Second Spectrum) sont chers et visent les clubs professionnels. Les caméras grand public (Veo, Pixellot) filment bien mais analysent peu la tactique. Les clubs amateurs, les académies et les championnats africains ou arabes n'ont presque rien d'abordable.

## Le service

- SaaS en libre-service : l'utilisateur uploade une vidéo et reçoit les clips.
- Entrées acceptées : caméra tactique (vue grand angle fixe du terrain) et, plus tard, vidéo TV.
- La plateforme est un **outil de traitement** : elle ne publie rien, ne conserve rien, et rend les clips uniquement à l'utilisateur.

## Cibles

- clubs amateurs et académies de football ;
- agents de joueurs ;
- joueurs qui veulent une vidéo de recrutement ;
- parents de jeunes joueurs.

## Concurrence

Prix indicatifs d'après les connaissances de Claude à la mi-2026, **non vérifiés** : à contrôler sur les sites avant toute décision.

| Service | Vidéo acceptée | Clips par joueur | Prix indicatif |
|---|---|---|---|
| Veo (fonction Player Spotlight) | Leur caméra uniquement, ou l'app Veo Go | Oui, en partie automatique | Caméra autour de 1 000 € + abonnement annuel d'environ 1 000 € ou plus |
| Trace (PlayerFocus) | Leur caméra uniquement | Oui, automatique, football jeunes | Abonnement par équipe et par saison |
| Pixellot, Spiideo | Leurs caméras | Surtout des highlights | Matériel + abonnement, sur devis |
| Hudl (avec Hudl Assist) | Vidéos uploadées | Oui, annotées par des humains | De quelques centaines à plusieurs milliers d'€ par an |
| Wyscout, Hudl Instat | Matchs pros de leur catalogue | Oui, annotés par des humains | Licences de plusieurs centaines à quelques milliers d'€ par an |
| SkillCorner, ReSpo.Vision, Track160 | TV ou tactique | Données de tracking, pas de clips grand public | B2B sur devis, souvent des dizaines de milliers d'€ par an |
| Nacsport, Metrica Sports | Toute vidéo | Découpage fait par le club avec l'outil | Licences d'environ 100 € à plus de 1 000 € |
| Kinovea, LongoMatch | Toute vidéo | Tagging manuel | Gratuits et open source |

**Le créneau libre :** n'importe quelle vidéo en entrée, sans caméra imposée, sans humain, en libre-service et à bas prix. Aucun acteur connu ne couvre les quatre à la fois.

## Modèle de prix envisagé

Notre coût est estimé entre 2 et 4 € par match (voir [plus-tard/couts.md](plus-tard/couts.md)).

| Offre | Prix envisagé |
|---|---|
| Paiement par match | 5 à 15 € |
| Abonnement club (nombre de matchs limité) | 30 à 100 € par mois |
| Vidéo de recrutement d'un joueur | 10 à 30 € |
