# Exécuter les campagnes sur Kaggle ou en local

Une **campagne** est une suite d'étapes du projet : `tests`, `donnees`, `reference` (non-régression complète), `banc` (banc des détecteurs), `trackers` (pipeline complet détecteurs × trackers), `qualite` (contrôle qualité YOLO11x, voir [12-controle-qualite-yolo.md](12-controle-qualite-yolo.md)). Les étapes sont définies une seule fois dans [src/scorefoot/campagne/etapes.py](../src/scorefoot/campagne/etapes.py) et lancées par le même exécuteur ([executeur.py](../src/scorefoot/campagne/executeur.py)) sur le Mac et sur Kaggle. Seuls changent le périphérique (`mps` ou `cuda`) et l'endroit où se trouvent le code et les données.

## Quand utiliser quoi

| Situation | Commande |
|---|---|
| Vérification rapide (quelques minutes, 1 extrait) | `.venv/bin/scorefoot campagne --ou local --rapide` |
| Une étape précise en local | `.venv/bin/scorefoot campagne --ou local --etapes reference` |
| Traitement long, quota Kaggle disponible | `.venv/bin/scorefoot campagne --ou kaggle --etapes banc trackers` |
| Kaggle avec du code pas encore poussé | ajouter `--source dataset` |
| Suivre puis récupérer | `.venv/bin/scorefoot campagne etat`, puis `.venv/bin/scorefoot campagne recuperer` |
| Tout d'un coup (lancement, attente, récupération) | ajouter `--attendre` |

Les résultats arrivent dans `data/campagnes/<date>-<local|kaggle>[-rapide]/` : `journal.json` (durée et code de retour de chaque étape), `log_<étape>.txt`, les résultats légers (comparaisons JSON, alertes et planches du contrôle qualité) et, pour Kaggle, `source.json` (dépôt, commit exact, date) et `lancement.json`. Quota Kaggle : 30 h de GPU par semaine ; la campagne complète en prend environ 3 à 4 h.

## Ce qui se passe sur Kaggle

Trois éléments privés, à créer une fois :

| Élément | Modèle versionné | Rôle |
|---|---|---|
| Notebook `score-foot-donnees` (sans GPU) | [kaggle/donnees.py](../kaggle/donnees.py) | Clone le dépôt, télécharge les vidéos et annotations publiques de SoccerTrack v2 (CC BY 4.0, 1,2 Go) depuis Hugging Face en vérifiant leurs empreintes. Sa sortie sert d'entrée aux campagnes : les vidéos ne passent jamais par le Mac. |
| Dataset `score-foot-points-cles` | (envoyé par `scorefoot campagne preparer`) | Les 4 fichiers de calibration à accès restreint, envoyés depuis le Mac (Kaggle n'a pas de compte Hugging Face). |
| Notebook `score-foot-campagne-gpu` (GPU T4) | [kaggle/campagne.py](../kaggle/campagne.py) | Clone le dépôt **au commit exact** du Mac, installe [kaggle/requirements-kaggle.txt](../kaggle/requirements-kaggle.txt) (mêmes versions que [pyproject.toml](../pyproject.toml), vérifié par un test) et le paquet, branche les données, lance l'exécuteur, écrit les résultats dans `/kaggle/working/resultats/`. |

`scorefoot campagne --ou kaggle` remplit le bloc `PARAMÈTRES` du modèle (dépôt, commit, étapes, mode rapide, source du code), puis enregistre et lance le notebook par le **serveur MCP de Kaggle** (outil `save_notebook`, même jeton que l'outil `kaggle`). Constaté le 5 décembre 2026 : un notebook lancé par `kaggle kernels push` ne peut pas lire les secrets (`ConnectionError` vers le service des secrets), un notebook lancé par le MCP ou par l'interface le peut. L'outil `kaggle` sert au reste : datasets, état, sorties. Les modèles peuvent aussi être collés tels quels dans un notebook créé à la main dans l'interface Kaggle.

**Source du code.** Par défaut (`--source github`), le lanceur refuse de partir si des fichiers sont modifiés ou si le commit n'est pas poussé : le notebook exécuterait sinon un autre code que celui du Mac. `--source dataset` envoie à la place le code local tel quel dans le dataset privé `score-foot-code` (utile pour tester avant de commiter).

## À faire une fois par l'utilisateur

Ni Claude ni le dépôt ne voient jamais ces jetons.

1. **Jeton GitHub pour Kaggle, en lecture seule.** Page : https://github.com/settings/personal-access-tokens/new
   - *Resource owner* : ton compte (`oumastmd`).
   - *Repository access* : **Only select repositories**, puis `oumastmd/score-foot`.
   - *Permissions > Repository permissions* : **Contents : Read-only** (*Metadata : Read-only* s'ajoute seul). Rien d'autre.
   - Si le clonage échoue avec `403` (« Write access to repository not granted »), le jeton n'a pas accès au dépôt : ouvrir le jeton sur https://github.com/settings/personal-access-tokens, *Edit*, corriger *Repository access* et *Contents*. La valeur du jeton ne change pas : le secret Kaggle reste bon.
2. **Secret Kaggle.** Dans l'éditeur d'un notebook Kaggle : *Add-ons > Secrets > Add Secret*, label `GITHUB_TOKEN`, valeur le jeton de l'étape 1. Le secret appartient au compte.
3. **Attacher le secret** à chaque notebook (une fois par notebook, conservé ensuite) : dans l'éditeur du notebook, *Add-ons > Secrets*, cocher `GITHUB_TOKEN`, puis *Save Version*. Notebooks : `score-foot-donnees` et `score-foot-campagne-gpu` (ce dernier existe après le premier `scorefoot campagne --ou kaggle`).
4. **Préparer Kaggle** (après commit et push) : `.venv/bin/scorefoot campagne preparer --ou kaggle`.
5. Après un redémarrage du Mac : `launchctl setenv KAGGLE_API_TOKEN "$(cat ~/.kaggle/access_token)"` (et `GITHUB_MCP_TOKEN` ci-dessous), puis rouvrir Claude.

À refaire seulement quand le jeton GitHub expire (étapes 1 et 2) ou quand les données de test changent (étape 4).

## Serveur MCP GitHub (pour Claude)

Il permet à Claude de lire le dépôt privé, les commits et les Actions depuis la conversation, par exemple pour vérifier que le commit lancé sur Kaggle est bien sur GitHub. Il est déclaré dans [.mcp.json](../.mcp.json) en **lecture seule** (`X-MCP-Readonly: true`, outils `context`, `repos`, `actions`). Les commits et les push continuent à passer par `git`, seulement à la demande de l'utilisateur.

1. Créer un **second** jeton fine-grained (https://github.com/settings/personal-access-tokens/new), limité à `oumastmd/score-foot`, en lecture seule : *Contents*, *Metadata*, *Actions*, *Pull requests*, *Issues*.
2. Le ranger hors du dépôt, sans qu'il apparaisse dans l'historique du terminal :
   ```bash
   mkdir -p ~/.github && read -s "?Jeton GitHub MCP : " T && printf '%s' "$T" > ~/.github/mcp_token && chmod 600 ~/.github/mcp_token && unset T
   ```
3. Le transmettre à l'application Claude (à refaire après chaque redémarrage du Mac), puis quitter et rouvrir Claude :
   ```bash
   launchctl setenv GITHUB_MCP_TOKEN "$(cat ~/.github/mcp_token)"
   ```
4. Dans Claude, approuver le serveur `github` à l'ouverture du projet.

## Règles

- Uniquement des **données publiques de test** (SoccerTrack v2, CC BY 4.0) : jamais de vidéo de client sur Kaggle ni sur aucun service tiers non européen.
- Le jeton GitHub est lu par `kaggle_secrets` à l'exécution, utilisé une fois pour cloner, puis retiré de l'adresse du dépôt cloné ; un message d'erreur de clonage est expurgé. Un test vérifie qu'aucun jeton n'est écrit dans les notebooks générés.
- Résultats légers seulement dans `/kaggle/working/resultats/` : pas de vidéo, pas de poids de modèle (le dépôt est copié dans `/tmp/score-foot`, hors de la sortie).
- Les notebooks et datasets restent **privés**.
