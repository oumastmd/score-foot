"""Notebook Kaggle « score-foot-donnees » : télécharge une fois les données publiques de test.

Modèle versionné, lancé par `scorefoot campagne preparer --ou kaggle`. Copie le code du dataset privé
« score-foot-code » (Kaggle n'accède jamais à GitHub), télécharge les vidéos et annotations publiques
de SoccerTrack v2 (CC BY 4.0) depuis Hugging Face en vérifiant leurs empreintes, et les laisse dans
/kaggle/working/data/raw/. Cette sortie sert d'entrée au notebook « score-foot-campagne-gpu » : les
vidéos ne passent jamais par le Mac. Les points clés (accès restreint) sont fournis à part, par le
dataset « score-foot-points-cles ».
"""

import glob
import os
import shutil
import subprocess
import sys

RACINE = "/tmp/score-foot"

# Kaggle peut ranger le contenu du dataset à sa racine ou dans code/ : on cherche le dossier du paquet.
trouves = [
    os.path.dirname(p)
    for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
    if os.path.isdir(os.path.join(os.path.dirname(p), "src/scorefoot"))
]
if not trouves:
    raise SystemExit("Code introuvable dans /kaggle/input (dataset score-foot-code, docs/13-kaggle.md).")
shutil.copytree(trouves[0], RACINE, dirs_exist_ok=True)
env = dict(os.environ, PYTHONPATH=os.path.join(RACINE, "src"))
code = subprocess.run(
    [sys.executable, "-c", "from scorefoot import donnees; raise SystemExit(donnees.executer(publics_seulement=True))"],
    cwd=RACINE,
    env=env,
).returncode
shutil.copytree(os.path.join(RACINE, "data/raw"), "/kaggle/working/data/raw", dirs_exist_ok=True)
print("Données publiques prêtes dans /kaggle/working/data/raw (erreurs : %d)" % code)
