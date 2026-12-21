"""Campagnes : étapes communes, modèles de notebook Kaggle (paramètres, absence de jeton), source du code."""

import ast

import pytest

from scorefoot.campagne import etapes, kaggle

# Ces tests lisent le dépôt git : absent sur Kaggle, où le code arrive sans .git.
SANS_GIT = pytest.mark.skipif(not (kaggle.RACINE / ".git").exists(), reason="pas de dépôt git (Kaggle)")


def test_selection_ordre_logique_et_nom_inconnu():
    assert [e.nom for e in etapes.selection(["qualite", "tests"])] == ["tests", "qualite"]
    assert [e.nom for e in etapes.selection(None)] == etapes.ORDRE
    with pytest.raises(ValueError, match="inconnues"):
        etapes.selection(["banc", "inexistante"])


def test_mode_rapide_reduit_le_volume():
    complet, rapide = etapes.etapes(False), etapes.etapes(True)
    assert "3" in rapide["banc"].commande and "3" not in complet["banc"].commande
    assert rapide["trackers"].commande.count("cbiou") == 1
    assert etapes.environnement("cuda", True) == {"SCOREFOOT_PERIPHERIQUE": "cuda", "SCOREFOOT_EXTRAITS": "117093:0"}
    assert "SCOREFOOT_EXTRAITS" not in etapes.environnement("mps", False)


def _parametres(code: str) -> dict:
    """Valeurs du bloc PARAMÈTRES d'un notebook généré (sans l'exécuter)."""
    bloc = code[code.index("# --- PARAMÈTRES ---") : code.index("# --- FIN DES PARAMÈTRES ---")]
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(bloc).body}


def test_notebook_campagne_rempli_et_valide():
    code = kaggle.generer_campagne(["banc", "trackers"], True)
    ast.parse(code)  # Python valide
    assert _parametres(code) == {"ETAPES": ["banc", "trackers"], "RAPIDE": True}
    assert _parametres(kaggle.generer_campagne(None, False))["ETAPES"] == []
    ast.parse(kaggle.generer_donnees())


def test_notebooks_sans_jeton_ni_acces_github():
    """Kaggle n'accède jamais à GitHub : ni clonage, ni secret, ni jeton dans les notebooks."""
    for code in (kaggle.generer_campagne(None, False), kaggle.generer_donnees()):
        assert "git clone" not in code and '"clone"' not in code
        assert "get_secret" not in code and "GITHUB_TOKEN" not in code
        assert "ghp_" not in code and "github_pat_" not in code


def test_remplir_refuse_un_parametre_absent():
    with pytest.raises(ValueError, match="absent"):
        kaggle.remplir("# --- PARAMÈTRES ---\nA = 1\n# --- FIN DES PARAMÈTRES ---\n", {"B": 2})


def test_requirements_kaggle_alignes_sur_pyproject():
    """Mêmes versions sur Kaggle qu'en local (source unique des paquets Kaggle)."""
    pyproject = (kaggle.RACINE / "pyproject.toml").read_text()
    for ligne in (kaggle.MODELES / "requirements-kaggle.txt").read_text().splitlines():
        if ligne.strip() and not ligne.startswith("#"):
            assert '"%s"' % ligne.strip() in pyproject, ligne


def test_source_github_refuse_un_arbre_modifie(monkeypatch):
    sorties = {"status": " M src/x.py\n", "rev-parse": "a" * 40 + "\n", "branch": "  origin/main\n"}
    monkeypatch.setattr(kaggle, "git", lambda *a: sorties[a[0]])
    with pytest.raises(RuntimeError, match="--source dataset"):
        kaggle.commit_publie()
    sorties["status"] = ""
    assert kaggle.commit_publie() == "a" * 40
    sorties["branch"] = ""
    with pytest.raises(RuntimeError, match="pas poussé"):
        kaggle.commit_publie()


@SANS_GIT
def test_dataset_de_code_copie_de_travail(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle, "PREPARATION", tmp_path)
    dossier, origine = kaggle.preparer_code("utilisateur", "dataset")
    for nom in ["src/scorefoot/campagne/executeur.py", "kaggle/campagne.py", "kaggle/requirements-kaggle.txt",
                "pyproject.toml", "configs/defaut.toml", "SOURCE.json"]:  # fmt: skip
        assert (dossier / "code" / nom).exists(), nom
    assert not list(dossier.rglob("__pycache__"))
    assert len(origine["commit"]) == 40 and origine["depot"] == kaggle.DEPOT


@SANS_GIT
def test_dataset_de_code_git_archive_du_commit(tmp_path, monkeypatch):
    """Source « github » : exactement les fichiers du commit (rien de non suivi), commit noté dans SOURCE.json."""
    monkeypatch.setattr(kaggle, "PREPARATION", tmp_path)
    commit = kaggle.git("rev-parse", "HEAD").strip()
    monkeypatch.setattr(kaggle, "commit_publie", lambda: commit)
    dossier, origine = kaggle.preparer_code("utilisateur", "github")
    assert origine == {"depot": kaggle.DEPOT, "commit": commit, "arbre_propre": True}
    assert (dossier / "code/src/scorefoot/campagne/executeur.py").exists()
    suivis = set(kaggle.git("ls-tree", "-r", "--name-only", commit, "src").split())
    copies = {str(p.relative_to(dossier / "code")) for p in (dossier / "code/src").rglob("*") if p.is_file()}
    assert copies == suivis
    with pytest.raises(ValueError, match="Source inconnue"):
        kaggle.preparer_code("utilisateur", "ftp")


def test_metadonnees_noyau_gpu_et_sources():
    m = kaggle.metadonnees_noyau("u/score-foot-campagne-gpu", True, ["u/score-foot-points-cles", "u/score-foot-code"],
                                 ["u/score-foot-donnees"], "NvidiaTeslaT4")  # fmt: skip
    assert m["is_private"] and m["enable_gpu"] and m["machine_shape"] == "NvidiaTeslaT4"
    assert m["dataset_sources"] == ["u/score-foot-points-cles", "u/score-foot-code"]
    assert m["kernel_sources"] == ["u/score-foot-donnees"] and m["code_file"] == "lancer.py"
    assert "machine_shape" not in kaggle.metadonnees_noyau("u/x", False, [], [], "NvidiaTeslaT4")


def test_etape_ballon_attache_le_jeu_teamtrack():
    assert "ballon" in etapes.ORDRE
    assert kaggle.jeux_kaggle(["ballon"])[-1] == "atomscott/teamtrack"
    assert "atomscott/teamtrack" not in kaggle.jeux_kaggle(["tests", "reference"])  # rien d'inutile à monter
    rapide = etapes.etapes(True)["ballon"].commande
    assert "--max-clips" in rapide and "--installer" in rapide
    meta = kaggle.metadonnees_noyau("u/n", True, ["u/score-foot-code", "atomscott/teamtrack"], [], "NvidiaTeslaT4")
    assert meta["dataset_sources"] == ["u/score-foot-code", "atomscott/teamtrack"]
