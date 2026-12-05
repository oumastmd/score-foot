"""Campagnes de traitement : la même définition s'exécute en local (Mac) ou sur Kaggle (GPU).

- `etapes`    : la liste des étapes (une seule définition, utilisée partout) ;
- `executeur` : exécute des étapes et range les résultats (même code en local et sur Kaggle) ;
- `local`     : lance l'exécuteur sur cette machine ;
- `kaggle`    : envoie le code sur Kaggle, lance le notebook GPU, suit son état, récupère les résultats.

Résultats, dans les deux cas : data/campagnes/<identifiant>/ avec journal.json, log_<étape>.txt
et les fichiers de résultats de chaque étape.
"""
