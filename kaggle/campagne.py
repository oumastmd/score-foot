# ruff: noqa: E402  (bloc PARAMÈTRES en tête, rempli par scorefoot.campagne.kaggle)
"""Notebook Kaggle « score-foot-campagne-gpu » : exécute une campagne score-foot sur GPU.

Modèle versionné. `scorefoot campagne --ou kaggle` remplit les PARAMÈTRES et le lance ; on peut aussi
le coller tel quel dans un notebook Kaggle et le lancer à la main.

1. récupère le code : clone du dépôt GitHub au commit demandé (dépôt privé : secret Kaggle
   GITHUB_TOKEN, jamais affiché), ou copie depuis un dataset de code (SOURCE_CODE = "dataset") ;
2. installe les dépendances (kaggle/requirements-kaggle.txt) et le paquet scorefoot ;
3. branche les données : sortie du notebook « score-foot-donnees » (vidéos, annotations) et
   dataset « score-foot-points-cles » (calibration) ;
4. lance l'exécuteur commun (le même qu'en local) sur le GPU ;
5. écrit les résultats légers dans /kaggle/working/resultats/ (métriques, rapports, logs, planches).

Prérequis (une fois) : docs/13-kaggle.md.
"""

# --- PARAMÈTRES ---
DEPOT = "https://github.com/oumastmd/score-foot.git"
REFERENCE = "main"  # branche, tag ou commit
ETAPES = []  # vide : toutes (tests, donnees, reference, banc, trackers, qualite)
RAPIDE = False  # True : vérification courte (1 extrait, peu d'images)
SOURCE_CODE = "github"  # "github" (clone) ou "dataset" (code envoyé depuis le Mac, non commité)
# --- FIN DES PARAMÈTRES ---

import glob
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

RACINE = "/tmp/score-foot"
RESULTATS = "/kaggle/working/resultats"


def jeton_github():
    """Secret Kaggle GITHUB_TOKEN (None s'il n'est pas attaché au notebook)."""
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        return None


def cloner():
    jeton = jeton_github()
    url = DEPOT.replace("https://", "https://x-access-token:%s@" % jeton) if jeton else DEPOT
    r = subprocess.run(["git", "clone", "--quiet", url, RACINE], capture_output=True, text=True)
    if r.returncode != 0:
        if not jeton:
            raise SystemExit(
                "Clonage impossible : secret GITHUB_TOKEN non disponible pour ce notebook "
                "(Add-ons > Secrets), voir docs/13-kaggle.md."
            )
        raise SystemExit(
            "Clonage refusé par GitHub avec le jeton (%s) : vérifier sa portée et ses droits "
            "(Contents : Read-only sur le dépôt)." % r.stderr.replace(jeton, "***").strip()[-300:]
        )
    subprocess.run(["git", "-C", RACINE, "remote", "set-url", "origin", DEPOT], check=True)  # retire le jeton
    subprocess.run(["git", "-C", RACINE, "checkout", "--quiet", REFERENCE], check=True)
    return subprocess.run(["git", "-C", RACINE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def copier_code_dataset():
    entree = os.path.dirname(glob.glob("/kaggle/input/**/code/pyproject.toml", recursive=True)[0])
    shutil.copytree(entree, RACINE, dirs_exist_ok=True)
    return "code du dataset (non commité)"


def installer():
    exigences = os.path.join(RACINE, "kaggle/requirements-kaggle.txt")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", exigences], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", RACINE], check=True)


def brancher_donnees():
    """Vidéos et annotations (lecture seule) et points clés, aux chemins attendus par le dépôt."""
    for source in glob.glob("/kaggle/input/**/data/raw/soccertrack_v2", recursive=True)[:1]:
        destination = os.path.join(RACINE, "data/raw/soccertrack_v2")
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        if not os.path.exists(destination):
            os.symlink(source, destination)
    for chemin in glob.glob("/kaggle/input/**/points_cles/*.json", recursive=True):
        seq = os.path.basename(chemin)[:-5]
        dossier = os.path.join(RACINE, "data/raw/soccertrack_v2_officiel/raw", seq)
        os.makedirs(dossier, exist_ok=True)
        shutil.copy(chemin, os.path.join(dossier, seq + "_keypoints.json"))


def main():
    os.makedirs(RESULTATS, exist_ok=True)
    commit = cloner() if SOURCE_CODE == "github" else copier_code_dataset()
    json.dump({"depot": DEPOT, "reference": REFERENCE, "commit": commit, "etapes": ETAPES, "rapide": RAPIDE,
               "date": datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(RESULTATS, "source.json"), "w"), indent=2)  # fmt: skip
    installer()
    brancher_donnees()
    env = dict(os.environ, SCOREFOOT_PERIPHERIQUE="cuda", PYTHONPATH=os.path.join(RACINE, "src"))
    if RAPIDE:
        env["SCOREFOOT_EXTRAITS"] = "117093:0"
    commande = [sys.executable, "-m", "scorefoot.campagne.executeur", "--racine", RACINE, "--sortie", RESULTATS]
    commande += (["--etapes", *ETAPES] if ETAPES else []) + (["--rapide"] if RAPIDE else [])
    subprocess.run(commande, cwd=RACINE, env=env)


main()
