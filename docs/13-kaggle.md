# Exécuter les campagnes sur Kaggle ou en local

Une **campagne** est une suite d'étapes du projet : `tests`, `donnees`, `reference` (non-régression complète), `banc` (banc des détecteurs), `trackers` (pipeline complet détecteurs × trackers), `qualite` (contrôle qualité YOLO11x, voir [12-controle-qualite-yolo.md](12-controle-qualite-yolo.md)), `ballon` (entraînement d'un détecteur de ballon, 35 min sur T4 ; attache le jeu public `atomscott/teamtrack` et installe `rfdetr[train]` sur Kaggle ; le Mac peut le faire avec `.venv-entrainement`, jamais dans `.venv`). Les étapes sont définies une seule fois dans [src/scorefoot/campagne/etapes.py](../src/scorefoot/campagne/etapes.py) et lancées par le même exécuteur ([executeur.py](../src/scorefoot/campagne/executeur.py)) sur le Mac et sur Kaggle. Seuls changent le périphérique (`mps` ou `cuda`) et l'endroit où se trouvent le code et les données.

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

**Méthode standard du projet (décision du 5 décembre 2026, à garder)** : tout passe par l'outil `kaggle` en ligne de commande, et **Kaggle n'accède jamais à GitHub** : le Mac envoie le code dans un dataset privé. Aucun jeton GitHub ni secret Kaggle n'est nécessaire ; ne pas réintroduire de clonage.

| Élément privé | Modèle versionné | Rôle |
|---|---|---|
| Dataset `score-foot-code` | (envoyé à chaque lancement) | Le code. `code/SOURCE.json` dit d'où il vient : dépôt, commit, arbre propre ou non. |
| Dataset `score-foot-points-cles` | (envoyé par `scorefoot campagne preparer`) | Les fichiers de calibration à accès restreint (Kaggle n'a pas de compte Hugging Face). |
| Notebook `score-foot-donnees` (sans GPU) | [kaggle/donnees.py](../kaggle/donnees.py) | Télécharge les vidéos et annotations publiques de SoccerTrack v2 (CC BY 4.0) depuis Hugging Face en vérifiant leurs empreintes. Sa sortie sert d'entrée aux campagnes : les vidéos ne passent jamais par le Mac. |
| Notebook `score-foot-campagne-gpu` (GPU T4 x2) | [kaggle/campagne.py](../kaggle/campagne.py) | Copie le code, installe [kaggle/requirements-kaggle.txt](../kaggle/requirements-kaggle.txt) (mêmes versions que [pyproject.toml](../pyproject.toml), vérifié par un test) et le paquet, branche les données, lance l'exécuteur, écrit les résultats dans `/kaggle/working/resultats/`. |

**Source du code.** Par défaut (`--source github`), le lanceur envoie un `git archive` du commit courant : il refuse de partir si des fichiers sont modifiés ou si le commit n'est pas poussé sur GitHub. La campagne correspond donc exactement à un commit du dépôt. `--source dataset` envoie la copie de travail telle quelle (essais avant commit) ; `SOURCE.json` le signale (`arbre_propre: false`).

**GPU.** Le seul GPU de Kaggle est le T4 x2 (`--accelerateur NvidiaTeslaT4`, par défaut). Le P100 est retiré : demandé, il tourne sur T4. Le TPU (`TpuV5E8`) ne sert pas à ce projet : RF-DETR, YOLO et les trackers sont écrits en PyTorch pour CUDA. Kaggle accepte **2 sessions GPU à la fois** au plus, et une session peut rester en file d'attente quand les T4 sont saturés.

**Pourquoi pas le serveur MCP ni les secrets (constaté le 5 décembre 2026).** Un notebook lancé par `kaggle kernels push` ne peut pas lire les secrets Kaggle (`ConnectionError`) ; un notebook lancé par le serveur MCP les lit, mais ses données d'entrée ne sont pas attachées. Envoyer le code en dataset évite les deux problèmes.

## À faire une fois par l'utilisateur

1. **Préparer Kaggle** (après commit et push) : `.venv/bin/scorefoot campagne preparer --ou kaggle`. À refaire quand les données de test changent.
2. Après un redémarrage du Mac : `launchctl setenv KAGGLE_API_TOKEN "$(cat ~/.kaggle/access_token)"` (et `GITHUB_MCP_TOKEN` ci-dessous), puis rouvrir Claude.

Le jeton GitHub et le secret Kaggle `GITHUB_TOKEN` créés le 5 décembre 2026 ne servent plus : on peut les supprimer (GitHub : https://github.com/settings/personal-access-tokens ; Kaggle : *Add-ons > Secrets* dans un notebook).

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
- Aucun jeton dans les fichiers envoyés : le jeton Kaggle reste dans `~/.kaggle/access_token` ; un test vérifie que les notebooks n'utilisent ni secret ni accès GitHub.
- Résultats légers seulement dans `/kaggle/working/resultats/` : pas de vidéo, pas de poids de modèle (le dépôt est copié dans `/tmp/score-foot`, hors de la sortie).
- Les notebooks et datasets restent **privés**.
