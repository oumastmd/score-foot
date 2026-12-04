# GPU dans le cloud pour l'entraînement

Comparaison du 4 décembre 2026, pour le fine-tuning de RF-DETR (phase 5 de [10-plan-refonte.md](10-plan-refonte.md)). **Les prix viennent surtout de sites comparateurs de 2026, qui ne sont pas toujours d'accord entre eux : les confirmer sur le site de chaque fournisseur avant de payer.** Aucun compte n'a été créé.

## Besoin

Affiner RF-DETR Medium sur des tuiles de SoccerTrack v2 (quelques milliers d'images). Une carte de **24 Go** (RTX 4090, L4, L40S) suffit pour commencer ; une **A100 80 Go** permet d'entraîner en plus haute résolution. Estimation à vérifier au premier essai : **2 à 10 heures de GPU par entraînement**.

## Comparaison

| Fournisseur | Type | GPU et prix indicatif / heure | Points forts | Points faibles |
|---|---|---|---|---|
| **Kaggle** | Gratuit | T4 ou P100 (16 Go), **30 h de GPU et 20 h de TPU par semaine** (quota de notre compte, vérifié le 4 décembre 2026 avec le serveur MCP), sessions de 12 h | Gratuit, parfait pour tester le script | Vieilles cartes, lentes ; quota variable |
| **Google Colab** | Payant à l'usage | 10 $ les 100 unités ; T4 ≈ 0,12 $/h, A100 40 Go ≈ 0,54 $/h | Simple | Sessions parfois coupées ; tarifs changeants |
| **RunPod** (Community Cloud) | Location | RTX 4090 ≈ 0,34 $, L40S ≈ 0,79 $, A100 80 Go ≈ 1,19 à 1,39 $, H100 ≈ 1,99 à 2,69 $ | Meilleur rapport prix/simplicité | Machines d'hébergeurs tiers |
| **RunPod** (Secure Cloud) | Location | RTX 4090 ≈ 0,74 à 0,89 $, A100 ≈ 1,59 à 1,79 $, H100 ≈ 2,89 à 4,39 $ | Centres de données certifiés | Environ 2 fois plus cher |
| **Vast.ai** | Place de marché | RTX 4090 ≈ 0,22 à 0,35 $, A100 80 Go ≈ 0,50 à 0,80 $, H100 dès ≈ 0,90 à 1,60 $ | Le moins cher | Fiabilité variable selon l'hébergeur |
| **Lambda** | Cloud géré | A100 ≈ 1,29 à 2,79 $, H100 ≈ 3,99 $ | Fiable, simple | Pas de RTX 4090 ; souvent complet |
| **Modal** | Paiement à la seconde | A100 ≈ 2,50 $, H100 ≈ 3,95 $ | 30 $ de crédit gratuit par mois ; rien ne tourne à vide | Plus cher à l'heure |
| **Scaleway** (France) | Cloud européen | L4 0,79 €, L40S 1,47 €, H100 2,73 à 2,87 € | Serveurs à Paris, RGPD, prix stables | Plus cher que RunPod ou Vast |
| **OVHcloud** (France) | Cloud européen | L40S ≈ 0,70 à 1,80 €, H100 ≈ 2,99 $ à 3,33 € | Européen, trafic sortant inclus | Prix très variables selon les sources |
| **Hetzner** (Allemagne) | Serveur au mois | RTX 4000 Ada ≈ 184 €/mois | Bon marché en continu | Pas de location à l'heure ; carte trop modeste |

## Mesure réelle : Kaggle face au Mac (4 décembre 2026)

Même banc d'essai sur les deux machines : 50 images (10 par extrait de référence), même code ([scripts/kaggle/banc_detecteurs.py](../scripts/kaggle/banc_detecteurs.py), préparé par [scripts/kaggle/preparer_banc.py](../scripts/kaggle/preparer_banc.py)). Sur Kaggle : dataset privé `score-foot-banc-detecteurs`, notebook privé `score-foot-banc-detecteurs-gpu`, lancé par l'outil `kaggle` et suivi par le serveur MCP.

| Détecteur | Rappel Mac | Rappel Kaggle | Temps / image Mac (M5 Pro, MPS) | Temps / image Kaggle (Tesla T4, CUDA) |
|---|---|---|---|---|
| RF-DETR Medium, tuiles 1088, float32 | 98,9 % | 98,9 % | 0,72 s | 0,74 s |
| **RF-DETR Medium, tuiles 1088, float16** | 98,9 % | 98,8 % | 0,32 s | **0,23 s** |
| YOLO11m, 4096 px (AGPL, référence) | 97,7 % | 97,7 % | **0,18 s** | 0,37 s |

- **Les résultats sont identiques** sur les deux machines (à 0,1 point près en float16) : le code se transporte sans surprise.
- **RF-DETR en float16 est 27 % plus rapide sur le T4** que sur le Mac. YOLO, lui, est 2 fois plus rapide sur le Mac.
- Durée totale du notebook : environ 3 min 30 de GPU (installation et téléchargement des poids compris), sur un quota de 30 h par semaine.
- **Conclusion** : le GPU gratuit de Kaggle n'est pas plus puissant que le Mac pour la simple détection. Son intérêt est **l'entraînement** (CUDA, la voie normale de RF-DETR) et le fait de **libérer le Mac** pendant les longs calculs (matchs complets).

## Coût estimé d'un entraînement

| Configuration | Prix / h | 5 h d'entraînement | 20 essais de réglage |
|---|---|---|---|
| RTX 4090 sur Vast.ai ou RunPod Community | 0,22 à 0,35 $ | 1 à 2 $ | 20 à 35 $ |
| A100 80 Go sur RunPod Community | 1,19 à 1,39 $ | 6 à 7 $ | 120 à 140 $ |
| L40S chez Scaleway | 1,47 € | ≈ 7 € | ≈ 150 € |

## Recommandation

1. **Tester gratuitement sur Kaggle** que le script d'entraînement marche, sur peu d'images.
2. **Entraîner sur RunPod** (RTX 4090 en Community Cloud, ou A100 80 Go si la mémoire manque). Les données d'entraînement sont **publiques** (SoccerTrack v2, CC BY 4.0) : une machine Community Cloud ne pose pas de problème de confidentialité. Vast.ai est encore moins cher mais moins prévisible.
3. **Plus tard, pour les vidéos des clients** (version SaaS) : un fournisseur **européen** (Scaleway ou OVHcloud, en France), à cause du RGPD et de la CNDP. Jamais de vidéos de clients sur des machines de particuliers.

Précautions :
- Sur RunPod et Vast.ai, on paie tant que la machine est allumée, même à vide : l'arrêter à la fin de l'entraînement, ou utiliser Modal (facturation à la seconde).
- Vérifier les conditions d'utilisation de Kaggle et de Colab avant un usage commercial de leur offre gratuite.
- Noter chaque modèle entraîné et ses données dans le journal de [09-licences.md](09-licences.md).

## Sources

- [Thunder Compute : prix RunPod 2026](https://www.thundercompute.com/blog/runpod-pricing-vs-thunder-compute)
- [Hackceleration : prix RunPod 2026](https://hackceleration.com/labs/runpod-pricing)
- [Tech Insider : RunPod, Lambda, Vast.ai 2026](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/)
- [Layer3Labs : RunPod](https://www.layer3labs.io/guides/is-runpod-worth-it)
- [PromptQuorum : test de RunPod](https://www.promptquorum.com/power-local-llm/runpod-review)
- [Vantaige : test de Vast.ai](https://vantaige.io/ai-tool/vast-ai)
- [AI Cost Calculators : comparaison des clouds GPU](https://aicostcalculators.com/gpu-cloud-pricing-comparison/)
- [Stork : alternatives à RunPod](https://www.stork.ai/blog/runpod-alternatives-gpu-cloud-2026)
- [Qovery : clouds GPU européens 2026](https://www.qovery.com/blog/best-european-gpu-clouds-self-hosting-llms-2026)
- [Compute Prices : Scaleway](https://computeprices.com/providers/scaleway)
- [PromptQuorum : GPU cloud européens et RGPD](https://www.promptquorum.com/local-llms/eu-cloud-gpu-gdpr-2026)
- [Compute Comparison : OVHcloud et Scaleway](https://computecomparison.com/compare-gpu-cloud-providers/ovhcloud-vs-scaleway)
- [GPU Hosted : meilleur cloud GPU en Europe](https://gpuhosted.com/en/best-gpu-cloud-europe/)
- [GetDeploying : Hetzner et Scaleway](https://getdeploying.com/hetzner-vs-scaleway)
- [GPU per Hour : GPU gratuits en 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [AI Credit Mart : quota GPU de Kaggle](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/)
- [McCormick ML : GPU et prix de Colab](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
