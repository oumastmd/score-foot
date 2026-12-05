"""Lanceur Kaggle : lance l'exécuteur commun sur un GPU Kaggle et récupère les résultats.

Trois éléments sur Kaggle, tous privés (procédure complète : docs/13-kaggle.md) :
- notebook « score-foot-donnees » (modèle kaggle/donnees.py) : télécharge une fois les vidéos et
  annotations publiques ; sa sortie sert d'entrée aux campagnes (les vidéos ne passent pas par le Mac) ;
- dataset « score-foot-points-cles » : les 4 fichiers de calibration à accès restreint, envoyés du Mac ;
- notebook « score-foot-campagne » (modèle kaggle/campagne.py) : récupère le code, installe les
  dépendances, branche les données et lance l'exécuteur commun.

Deux sources pour le code de la campagne :
- « github » (par défaut) : le notebook clone le dépôt au commit courant, avec le secret Kaggle
  GITHUB_TOKEN. Il faut que le commit soit poussé et l'arbre de travail propre ;
- « dataset » : le code local (même non commité) est envoyé dans le dataset privé « score-foot-code ».

Le jeton Kaggle reste dans ~/.kaggle/access_token (outil `kaggle`) et le jeton GitHub dans les secrets
Kaggle : aucun des deux n'apparaît dans les fichiers envoyés.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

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
SLUG_NOYAU = "score-foot-campagne"
SOURCES = ["github", "dataset"]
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


def generer_campagne(noms: list[str] | None, rapide: bool, source: str, reference: str) -> str:
    if source not in SOURCES:
        raise ValueError("Source inconnue %r (choix : %s)" % (source, ", ".join(SOURCES)))
    parametres = {"DEPOT": DEPOT, "REFERENCE": reference, "ETAPES": list(noms or []), "RAPIDE": rapide,
                  "SOURCE_CODE": source}  # fmt: skip
    return remplir((MODELES / "campagne.py").read_text(), parametres)


def generer_donnees(reference: str) -> str:
    return remplir((MODELES / "donnees.py").read_text(), {"DEPOT": DEPOT, "REFERENCE": reference})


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


def preparer_code(user: str) -> Path:
    dossier = PREPARATION / SLUG_CODE
    shutil.rmtree(dossier, ignore_errors=True)
    ignorer = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for nom in CODE:
        source = RACINE / nom
        if source.is_dir():
            shutil.copytree(source, dossier / "code" / nom, ignore=ignorer)
        else:
            (dossier / "code").mkdir(parents=True, exist_ok=True)
            shutil.copy(source, dossier / "code" / nom)
    meta = {"title": "score-foot code", "id": "%s/%s" % (user, SLUG_CODE), "licenses": [{"name": "other"}],
            "description": "Code privé du projet score-foot (copie de travail, non publiée)."}  # fmt: skip
    json.dump(meta, open(dossier / "dataset-metadata.json", "w"), indent=2, ensure_ascii=False)
    return dossier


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


def pousser_noyau(user: str, slug: str, code: str, gpu: bool, datasets: list[str], noyaux: list[str]) -> str:
    dossier = PREPARATION / slug
    shutil.rmtree(dossier, ignore_errors=True)
    dossier.mkdir(parents=True)
    (dossier / "lancer.py").write_text(code)
    meta = {"id": "%s/%s" % (user, slug), "title": slug, "code_file": "lancer.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": ["%s/%s" % (user, d) for d in datasets], "competition_sources": [],
            "kernel_sources": ["%s/%s" % (user, k) for k in noyaux]}  # fmt: skip
    json.dump(meta, open(dossier / "kernel-metadata.json", "w"), indent=2)
    kaggle("kernels", "push", "-p", str(dossier))
    return meta["id"]


# --- Actions ---


def preparer() -> None:
    """À faire une fois (puis quand les données de test changent) : points clés et notebook de données."""
    user = utilisateur()
    envoyer_dataset(preparer_points_cles(user), SLUG_POINTS, user)
    noyau = pousser_noyau(user, SLUG_DONNEES, generer_donnees(commit_publie()), False, [], [])
    print("Dataset des points clés envoyé ; notebook de données lancé : https://www.kaggle.com/code/%s" % noyau)
    print("Attacher le secret GITHUB_TOKEN à ce notebook s'il échoue (docs/13-kaggle.md), puis relancer.")


def lancer(noms: list[str] | None, rapide: bool, source: str = "github") -> str:
    """Lance le notebook GPU de campagne. Renvoie l'identifiant de la campagne."""
    user = utilisateur()
    if "COMPLETE" not in kaggle("kernels", "status", "%s/%s" % (user, SLUG_DONNEES), verifier=False):
        raise RuntimeError("Le notebook de données n'est pas prêt : `scorefoot campagne preparer --ou kaggle`.")
    datasets = [SLUG_POINTS]
    if source == "github":
        reference = commit_publie()
    else:
        reference = "dataset"
        envoyer_dataset(preparer_code(user), SLUG_CODE, user)
        datasets.append(SLUG_CODE)
    noyau = pousser_noyau(user, SLUG_NOYAU, generer_campagne(noms, rapide, source, reference), True, datasets,
                          [SLUG_DONNEES])  # fmt: skip
    ident = identifiant("kaggle", rapide)
    (DOSSIER / ident).mkdir(parents=True, exist_ok=True)
    lancement = {"noyau": noyau, "etapes": noms, "rapide": rapide, "source": source, "reference": reference}
    json.dump(lancement, open(DOSSIER / ident / "lancement.json", "w"), indent=2, ensure_ascii=False)
    print("Notebook lancé : https://www.kaggle.com/code/%s" % noyau)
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
