# ruff: noqa: E402  (bloc PARAMÈTRES en tête, rempli par scorefoot.campagne.kaggle)
"""Notebook Kaggle « score-foot-campagne-gpu » : exécute une campagne score-foot sur GPU.

Modèle versionné. `scorefoot campagne --ou kaggle` remplit les PARAMÈTRES et le lance avec l'outil
`kaggle` ; on peut aussi le coller tel quel dans un notebook Kaggle qui a les mêmes entrées.

1. copie le code du dataset privé « score-foot-code » (envoyé du Mac : `git archive` d'un commit
   poussé, décrit dans code/SOURCE.json) ; Kaggle n'accède jamais à GitHub ;
2. installe les dépendances (kaggle/requirements-kaggle.txt) et le paquet scorefoot ;
3. branche les données : sortie du notebook « score-foot-donnees » (vidéos, annotations) et
   dataset « score-foot-points-cles » (calibration) ;
4. lance l'exécuteur commun (le même qu'en local) sur le GPU ;
5. écrit les résultats légers dans /kaggle/working/resultats/ (métriques, rapports, logs, planches).

Procédure : docs/13-kaggle.md.
"""

# --- PARAMÈTRES ---
ETAPES = []  # vide : toutes (tests, donnees, reference, banc, trackers, qualite)
RAPIDE = False  # True : vérification courte (1 extrait, peu d'images)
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


def copier_code():
    """Copie modifiable du code envoyé par le Mac ; renvoie sa provenance (dépôt, commit, arbre propre)."""
    # Kaggle peut ranger le contenu du dataset à sa racine ou dans code/ : on cherche le dossier du paquet.
    trouves = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
               if os.path.isdir(os.path.join(os.path.dirname(p), "src/scorefoot"))]  # fmt: skip
    if not trouves:
        raise SystemExit("Code introuvable dans /kaggle/input (dataset score-foot-code, docs/13-kaggle.md) : %s"
                         % sorted(glob.glob("/kaggle/input/*/*"))[:20])  # fmt: skip
    shutil.copytree(trouves[0], RACINE, dirs_exist_ok=True)
    return json.load(open(os.path.join(RACINE, "SOURCE.json")))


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
    # Kaggle peut aplatir le dataset : les fichiers <séquence>.json sont avec ou sans dossier points_cles/.
    for chemin in glob.glob("/kaggle/input/*points-cles*/**/[0-9]*.json", recursive=True):
        seq = os.path.basename(chemin)[:-5]
        dossier = os.path.join(RACINE, "data/raw/soccertrack_v2_officiel/raw", seq)
        os.makedirs(dossier, exist_ok=True)
        shutil.copy(chemin, os.path.join(dossier, seq + "_keypoints.json"))


def main():
    os.makedirs(RESULTATS, exist_ok=True)
    source = copier_code() | {"etapes": ETAPES, "rapide": RAPIDE, "date": datetime.now().isoformat(timespec="seconds")}
    json.dump(source, open(os.path.join(RESULTATS, "source.json"), "w"), indent=2)
    print("Code : commit %s (arbre propre : %s)" % (source["commit"][:7], source["arbre_propre"]), flush=True)
    installer()
    brancher_donnees()
    env = dict(os.environ, SCOREFOOT_PERIPHERIQUE="cuda", SCOREFOOT_PUBLICS_SEULEMENT="1",
               PYTHONPATH=os.path.join(RACINE, "src"))  # fmt: skip
    if RAPIDE:
        env["SCOREFOOT_EXTRAITS"] = "117093:0"
    commande = [sys.executable, "-m", "scorefoot.campagne.executeur", "--racine", RACINE, "--sortie", RESULTATS]
    commande += (["--etapes", *ETAPES] if ETAPES else []) + (["--rapide"] if RAPIDE else [])
    subprocess.run(commande, cwd=RACINE, env=env)


main()
