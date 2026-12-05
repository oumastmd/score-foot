# ruff: noqa: E402  (bloc PARAMÈTRES en tête, rempli par scorefoot.campagne.kaggle)
"""Notebook Kaggle « score-foot-donnees » : télécharge une fois les données publiques de test.

Modèle versionné, lancé par `scorefoot campagne donnees`. Clone le dépôt (secret GITHUB_TOKEN pour un
dépôt privé), télécharge les vidéos et annotations publiques de SoccerTrack v2 (CC BY 4.0) depuis
Hugging Face en vérifiant leurs empreintes, et les laisse dans /kaggle/working/data/raw/. Cette sortie
sert d'entrée au notebook « score-foot-campagne-gpu » : les vidéos ne passent jamais par le Mac.
Les points clés (accès restreint) sont fournis à part, par le dataset « score-foot-points-cles ».
"""

# --- PARAMÈTRES ---
DEPOT = "https://github.com/oumastmd/score-foot.git"
REFERENCE = "main"
# --- FIN DES PARAMÈTRES ---

import os
import shutil
import subprocess
import sys

RACINE = "/tmp/score-foot"


def jeton_github():
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        return None


jeton = jeton_github()
url = DEPOT.replace("https://", "https://x-access-token:%s@" % jeton) if jeton else DEPOT
r = subprocess.run(["git", "clone", "--quiet", url, RACINE], capture_output=True, text=True)
if r.returncode != 0:
    if not jeton:
        raise SystemExit("Clonage impossible : secret GITHUB_TOKEN absent de ce notebook (docs/13-kaggle.md).")
    raise SystemExit("Clonage refusé par GitHub avec le jeton (%s) : vérifier sa portée et ses droits (Contents : "
                     "Read-only sur le dépôt)." % r.stderr.replace(jeton, "***").strip()[-300:])  # fmt: skip
subprocess.run(["git", "-C", RACINE, "remote", "set-url", "origin", DEPOT], check=True)
subprocess.run(["git", "-C", RACINE, "checkout", "--quiet", REFERENCE], check=True)

env = dict(os.environ, PYTHONPATH=os.path.join(RACINE, "src"))
code = subprocess.run(
    [sys.executable, "-c", "from scorefoot import donnees; raise SystemExit(donnees.executer(publics_seulement=True))"],
    cwd=RACINE,
    env=env,
).returncode
shutil.copytree(os.path.join(RACINE, "data/raw"), "/kaggle/working/data/raw", dirs_exist_ok=True)
print("Données publiques prêtes dans /kaggle/working/data/raw (erreurs : %d)" % code)
