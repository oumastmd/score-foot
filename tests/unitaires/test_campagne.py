"""Campagnes : étapes communes, modèles de notebook Kaggle (paramètres, absence de jeton), source du code."""

import ast

import pytest

from scorefoot.campagne import etapes, kaggle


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
    code = kaggle.generer_campagne(["banc", "trackers"], True, "github", "abc1234")
    ast.parse(code)  # Python valide
    assert _parametres(code) == {"DEPOT": kaggle.DEPOT, "REFERENCE": "abc1234", "ETAPES": ["banc", "trackers"],
                                 "RAPIDE": True, "SOURCE_CODE": "github"}  # fmt: skip
    assert _parametres(kaggle.generer_campagne(None, False, "dataset", "dataset"))["ETAPES"] == []
    with pytest.raises(ValueError, match="Source inconnue"):
        kaggle.generer_campagne(None, False, "ftp", "main")


def test_notebooks_sans_jeton_ecrit():
    """Le jeton GitHub est lu dans les secrets Kaggle à l'exécution, jamais écrit dans le notebook."""
    for code in (kaggle.generer_campagne(None, False, "github", "main"), kaggle.generer_donnees("main")):
        assert 'get_secret("GITHUB_TOKEN")' in code
        assert "ghp_" not in code and "github_pat_" not in code
        assert "set-url" in code  # l'URL avec jeton est retirée du dépôt cloné
        assert kaggle.DEPOT in code and "@github.com" not in code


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


def test_dataset_de_code_contient_le_necessaire(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle, "PREPARATION", tmp_path)
    dossier = kaggle.preparer_code("utilisateur")
    for nom in ["src/scorefoot/campagne/executeur.py", "kaggle/campagne.py", "kaggle/requirements-kaggle.txt",
                "pyproject.toml", "configs/defaut.toml"]:  # fmt: skip
        assert (dossier / "code" / nom).exists(), nom
    assert not list(dossier.rglob("__pycache__"))


def test_reponse_mcp_en_flux_sse():
    texte = 'event: message\ndata: {"result":{"content":[{"type":"text","text":"{\\"version_number\\": 6}"}]},"id":1}\n'
    assert kaggle.lire_reponse_mcp(texte, "save_notebook") == {"version_number": 6}
    erreur = 'data: {"result":{"isError":true,"content":[{"type":"text","text":"refusé"}]},"id":1}\n'
    with pytest.raises(RuntimeError, match="refusé"):
        kaggle.lire_reponse_mcp(erreur, "save_notebook")
    with pytest.raises(RuntimeError, match="inconnu"):
        kaggle.lire_reponse_mcp('{"error":{"message":"outil inconnu"},"id":1}', "x")


def test_requete_notebook_privee_et_lancee():
    """Save & Run All, privé, sources complètes : sans ce type d'exécution, pas de secrets."""
    r = kaggle.requete_notebook("u/score-foot-campagne-gpu", "print(1)", True, ["u/score-foot-points-cles"],
                                ["u/score-foot-donnees"])  # fmt: skip
    assert r["kernelExecutionType"] == "SaveAndRunAll" and r["isPrivate"] and r["enableGpu"]
    assert r["datasetDataSources"] == ["u/score-foot-points-cles"]
    assert r["kernelDataSources"] == r["kernelDataSourcesSetter"] == ["u/score-foot-donnees"]
    assert r["datasetDataSourcesSetter"] == ["u/score-foot-points-cles"]  # sans « Setter », rien n'est attaché
    assert r["newTitle"] == "score-foot-campagne-gpu"
