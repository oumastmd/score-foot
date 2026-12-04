# Estimation des coûts

Estimations à confirmer sur de vrais matchs.

## Calcul vision (GPU)

| Option | Coût par match de 90 minutes |
|---|---|
| GPU cloud (par exemple une T4 ou une L4) | environ 1 à 3 € |
| GPU local (RTX 3060/4060, achat unique de 300 à 500 €) | quasi gratuit ensuite |
| Mac Apple Silicon (MPS) | suffisant pour développer et tester, trop lent pour la production |

## LLM de vérification (cascade)

Hypothèses :
- environ 800 actions par match ;
- 6 images de 640×360 par clip vérifié, soit environ 2 500 tokens en entrée ;
- une réponse JSON courte.

Tarifs de l'API Claude (cache du 3 novembre 2026, à revérifier) :
- Claude Haiku 5.5 : 0,10 $ par million de tokens en entrée et 0,50 $ en sortie, pour des prompts jusqu'à 100 000 tokens ;
- Claude Opus 5.5 : 4 $ en entrée et 20 $ en sortie.

| Étape | Clips concernés | Coût par clip | Coût par match |
|---|---|---|---|
| Claude Haiku 5.5 | environ 150 (20 %) | environ 0,0005 $ | environ 0,08 $ |
| Claude Opus 5.5, effort bas | environ 30 (4 %) | environ 0,02 $ | environ 0,60 $ |
| **Total LLM** | | | **moins de 1 $ par match** |

Avec l'API Batch (50 % moins chère) : environ 0,35 $ par match.

## Total

**Environ 2 à 4 € par match**, GPU compris. Le calcul vision coûte plus cher que le LLM.

## Le levier le plus important

Une **caméra fixe** qui filme tout le terrain fait gagner plus en précision que n'importe quel LLM. La vidéo TV est le cas le plus difficile et le plus coûteux.
