"""Lanceur Kaggle : lance l'exécuteur commun sur un GPU Kaggle et récupère les résultats.

Tout passe par l'outil `kaggle` en ligne de commande. Kaggle n'accède jamais à GitHub : le Mac
envoie le code dans le dataset privé « score-foot-code ». Aucun jeton GitHub n'est nécessaire.
(Un notebook lancé par `kaggle kernels push` ne peut pas lire les secrets Kaggle, et le serveur
MCP n'attache pas les données : constaté le 5 décembre 2026.)

Quatre éléments sur Kaggle, tous privés (procédure : docs/13-kaggle.md) :
- dataset « score-foot-code » : le code, avec code/SOURCE.json (dépôt, commit, arbre propre ou non) ;
- dataset « score-foot-points-cles » : les fichiers de calibration à accès restreint ;
- notebook « score-foot-donnees » (modèle kaggle/donnees.py) : télécharge une fois les vidéos et
  annotations publiques ; sa sortie sert d'entrée aux campagnes (les vidéos ne passent pas par le Mac) ;
- notebook « score-foot-campagne-gpu » (modèle kaggle/campagne.py) : installe les dépendances,
  branche les données et lance l'exécuteur commun.

Deux sources pour le code :
- « github » (par défaut) : `git archive` du commit courant, qui doit être poussé sur GitHub, avec un
  arbre de travail propre : la campagne correspond exactement à un commit du dépôt ;
- « dataset » : la copie de travail telle quelle, même non commitée (essais).

Le jeton Kaggle reste dans ~/.kaggle/access_token : il n'apparaît dans aucun fichier envoyé.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from scorefoot.campagne import etapes
from scorefoot.campagne.local import DOSSIER, identifiant
from scorefoot.config import RACINE
from scorefoot.regression import EXTRAITS_REFERENCE, Extrait

KAGGLE = str(RACINE / ".venv/bin/kaggle")
MODELES = RACINE / "kaggle"
PREPARATION = RACINE / "data/kaggle"
DEPOT = "https://github.com/oumastmd/score-foot.git"
SLUG_CODE = "score-foot-code"
SLUG_POINTS = "score-foot-points-cles"
SLUG_DONNEES = "score-foot-donnees"
SLUG_NOYAU = "score-foot-campagne-gpu"
SOURCES = ["github", "dataset"]
ACCELERATEUR = "NvidiaTeslaT4"  # GPU T4 x2, le seul GPU de Kaggle (le P100 est retiré : il tourne sur T4)
CODE = ["src", "configs", "scripts", "tests", "kaggle", "pyproject.toml"]
CITATION = """Points clés : SoccerTrack v2, Atom Scott et al., arXiv:2508.01802, \
https://huggingface.co/datasets/atomscott/soccertrack-v2, licence CC BY 4.0 \
(https://creativecommons.org/licenses/by/4.0/). Fichiers repris sans modification."""


def kaggle(*args: str, verifier: bool = True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    if verifier and r.returncode != 0:
        raise RuntimeError("kaggle %s : %s" % (" ".join(args), (r.stderr or r.stdout)[-500:]))
    return r.stdout


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(RACINE), *args], capture_output=True, text=True, check=True).stdout


def utilisateur() -> str:
    for ligne in kaggle("config", "view").splitlines():
        if "username:" in ligne:
            return ligne.split(":", 1)[1].strip()
    raise RuntimeError("Nom d'utilisateur Kaggle introuvable : `kaggle config view` (voir docs/13-kaggle.md)")


# --- Modèles de notebook ---


def remplir(modele: str, parametres: dict) -> str:
    """Remplace les valeurs du bloc PARAMÈTRES d'un modèle (une ligne `NOM = valeur` par paramètre)."""
    debut, fin = modele.index("# --- PARAMÈTRES ---"), modele.index("# --- FIN DES PARAMÈTRES ---")
    bloc = modele[debut:fin]
    for nom, valeur in parametres.items():
        ligne = "%s = %r" % (nom, valeur)
        bloc, n = re.subn(r"(?m)^%s = .*$" % re.escape(nom), lambda _m, ligne=ligne: ligne, bloc)
        if n != 1:
            raise ValueError("Paramètre %s absent du modèle" % nom)
    return modele[:debut] + bloc + modele[fin:]


def generer_campagne(noms: list[str] | None, rapide: bool) -> str:
    return remplir((MODELES / "campagne.py").read_text(), {"ETAPES": list(noms or []), "RAPIDE": rapide})


def generer_donnees() -> str:
    return (MODELES / "donnees.py").read_text()


# --- Code : GitHub ou dataset ---


def commit_publie() -> str:
    """Commit courant, s'il est sur GitHub et que l'arbre de travail est propre ; sinon erreur explicite."""
    modifies = [ligne for ligne in git("status", "--porcelain").splitlines() if ligne.strip()]
    if modifies:
        raise RuntimeError(
            "%d fichier(s) modifié(s) ou non suivi(s) : le notebook ne verrait pas ces changements. "
            "Commiter et pousser, ou lancer avec --source dataset (code local envoyé tel quel)." % len(modifies)
        )
    commit = git("rev-parse", "HEAD").strip()
    if not git("branch", "-r", "--contains", commit).strip():
        raise RuntimeError("Le commit %s n'est pas poussé sur GitHub : `git push`, ou --source dataset." % commit[:7])
    return commit


def preparer_code(user: str, source: str) -> tuple[Path, dict]:
    """Dossier du dataset de code : `git archive` du commit poussé, ou copie de travail."""
    if source not in SOURCES:
        raise ValueError("Source inconnue %r (choix : %s)" % (source, ", ".join(SOURCES)))
    dossier = PREPARATION / SLUG_CODE
    shutil.rmtree(dossier, ignore_errors=True)
    (dossier / "code").mkdir(parents=True)
    if source == "github":
        commit = commit_publie()
        archive = subprocess.run(["git", "-C", str(RACINE), "archive", "--format=tar", commit, *CODE],
                                 capture_output=True, check=True).stdout  # fmt: skip
        with tarfile.open(fileobj=io.BytesIO(archive)) as t:
            t.extractall(dossier / "code", filter="data")
        origine = {"depot": DEPOT, "commit": commit, "arbre_propre": True}
    else:
        ignorer = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
        for nom in CODE:
            src = RACINE / nom
            if src.is_dir():
                shutil.copytree(src, dossier / "code" / nom, ignore=ignorer)
            else:
                shutil.copy(src, dossier / "code" / nom)
        propre = not git("status", "--porcelain").strip()
        origine = {"depot": DEPOT, "commit": git("rev-parse", "HEAD").strip(), "arbre_propre": propre}
    json.dump(origine, open(dossier / "code/SOURCE.json", "w"), indent=2)
    meta = {"title": "score-foot code", "id": "%s/%s" % (user, SLUG_CODE), "licenses": [{"name": "other"}],
            "description": "Code privé du projet score-foot (non publié)."}  # fmt: skip
    json.dump(meta, open(dossier / "dataset-metadata.json", "w"), indent=2, ensure_ascii=False)
    return dossier, origine


def preparer_points_cles(user: str) -> Path:
    dossier = PREPARATION / SLUG_POINTS
    shutil.rmtree(dossier, ignore_errors=True)
    (dossier / "points_cles").mkdir(parents=True)
    for texte in EXTRAITS_REFERENCE:
        x = Extrait.depuis_texte(texte)
        shutil.copy(x.points_cles, dossier / "points_cles" / ("%s.json" % x.sequence))
    meta = {"title": "score-foot points cles", "id": "%s/%s" % (user, SLUG_POINTS),
            "licenses": [{"name": "CC-BY-4.0"}], "description": CITATION}  # fmt: skip
    json.dump(meta, open(dossier / "dataset-metadata.json", "w"), indent=2, ensure_ascii=False)
    return dossier


def envoyer_dataset(dossier: Path, slug: str, user: str) -> None:
    ident = "%s/%s" % (user, slug)
    existe = subprocess.run([KAGGLE, "datasets", "status", ident], capture_output=True, text=True).returncode == 0
    if existe:
        kaggle("datasets", "version", "-p", str(dossier), "-m", "mise à jour", "--dir-mode", "zip")
    else:
        kaggle("datasets", "create", "-p", str(dossier), "--dir-mode", "zip")
    for _ in range(60):  # le dataset doit être prêt avant de lancer un notebook
        if "ready" in kaggle("datasets", "status", ident, verifier=False).lower():
            return
        time.sleep(5)


def metadonnees_noyau(ident: str, gpu: bool, datasets: list[str], noyaux: list[str], accelerateur: str) -> dict:
    meta = {"id": ident, "title": ident.split("/")[1], "code_file": "lancer.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": datasets, "competition_sources": [], "kernel_sources": noyaux}  # fmt: skip
    if gpu:
        meta["machine_shape"] = accelerateur
    return meta


def pousser_noyau(user: str, slug: str, code: str, gpu: bool, datasets: list[str], noyaux: list[str],
                  accelerateur: str = ACCELERATEUR) -> str:  # fmt: skip
    """Enregistre et lance un notebook avec `kaggle kernels push`. Renvoie son identifiant."""
    ident = "%s/%s" % (user, slug)
    dossier = PREPARATION / slug
    shutil.rmtree(dossier, ignore_errors=True)
    dossier.mkdir(parents=True)
    (dossier / "lancer.py").write_text(code)
    meta = metadonnees_noyau(ident, gpu, [d if "/" in d else "%s/%s" % (user, d) for d in datasets],
                             ["%s/%s" % (user, k) for k in noyaux], accelerateur)  # fmt: skip
    json.dump(meta, open(dossier / "kernel-metadata.json", "w"), indent=2)
    sortie = kaggle("kernels", "push", "-p", str(dossier))
    if "error" in sortie.lower():  # l'outil renvoie 0 même quand Kaggle refuse (ex. 2 sessions GPU au plus)
        raise RuntimeError("Kaggle refuse le notebook %s : %s" % (ident, sortie.strip()[-300:]))
    return ident


# --- Actions ---


def preparer(source: str = "github") -> None:
    """À faire une fois (puis quand les données de test changent) : code, points clés, notebook de données."""
    user = utilisateur()
    envoyer_dataset(preparer_points_cles(user), SLUG_POINTS, user)
    envoyer_dataset(preparer_code(user, source)[0], SLUG_CODE, user)
    noyau = pousser_noyau(user, SLUG_DONNEES, generer_donnees(), False, [SLUG_CODE], [])
    print("Datasets envoyés ; notebook de données lancé : https://www.kaggle.com/code/%s" % noyau)


def jeux_kaggle(noms: list[str] | None) -> list[str]:
    """Jeux attachés au notebook : les nôtres (nom court) et les jeux publics des étapes demandées (nom complet)."""
    publics = {j for n in (noms or etapes.ORDRE) for j in etapes.JEUX_KAGGLE.get(n, [])}
    return [SLUG_POINTS, SLUG_CODE, *sorted(publics)]


def lancer(noms: list[str] | None, rapide: bool, source: str = "github", accelerateur: str = ACCELERATEUR) -> str:
    """Envoie le code et lance le notebook GPU de campagne. Renvoie l'identifiant de la campagne."""
    user = utilisateur()
    if "COMPLETE" not in kaggle("kernels", "status", "%s/%s" % (user, SLUG_DONNEES), verifier=False):
        raise RuntimeError("Le notebook de données n'est pas prêt : `scorefoot campagne preparer --ou kaggle`.")
    dossier, origine = preparer_code(user, source)
    envoyer_dataset(dossier, SLUG_CODE, user)
    noyau = pousser_noyau(user, SLUG_NOYAU, generer_campagne(noms, rapide), True, jeux_kaggle(noms), [SLUG_DONNEES],
                          accelerateur)  # fmt: skip
    ident = identifiant("kaggle", rapide)
    (DOSSIER / ident).mkdir(parents=True, exist_ok=True)
    lancement = {"noyau": noyau, "etapes": noms, "rapide": rapide, "source": source, "accelerateur": accelerateur,
                 **origine}  # fmt: skip
    json.dump(lancement, open(DOSSIER / ident / "lancement.json", "w"), indent=2, ensure_ascii=False)
    print("Notebook lancé : https://www.kaggle.com/code/%s (commit %s)" % (noyau, origine["commit"][:7]))
    print("Campagne : data/campagnes/%s (suivre : scorefoot campagne etat)" % ident)
    return ident


def derniere_campagne() -> tuple[str, str]:
    """(identifiant, notebook) de la dernière campagne Kaggle lancée depuis cette machine."""
    campagnes = sorted(p.name for p in DOSSIER.glob("*-kaggle*") if (p / "lancement.json").exists())
    if not campagnes:
        raise RuntimeError("Aucune campagne Kaggle lancée depuis cette machine.")
    return campagnes[-1], json.load(open(DOSSIER / campagnes[-1] / "lancement.json"))["noyau"]


def etat() -> str:
    return kaggle("kernels", "status", derniere_campagne()[1]).strip()


def attendre(intervalle_s: int = 120, maximum_h: float = 12) -> str:
    for _ in range(int(maximum_h * 3600 / intervalle_s)):
        s = etat()
        if any(m in s for m in ("COMPLETE", "ERROR", "CANCEL")):
            return s
        time.sleep(intervalle_s)
    return etat()


def recuperer() -> Path:
    """Télécharge les résultats de la dernière campagne Kaggle dans data/campagnes/<identifiant>/."""
    ident, noyau = derniere_campagne()
    sortie = DOSSIER / ident
    temporaire = sortie / "_telechargement"
    kaggle("kernels", "output", noyau, "-p", str(temporaire))
    source = temporaire / "resultats" if (temporaire / "resultats").exists() else temporaire
    shutil.copytree(source, sortie, dirs_exist_ok=True)
    shutil.rmtree(temporaire)
    print("Résultats : %s" % sortie.relative_to(RACINE))
    return sortie
