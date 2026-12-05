"""Validation sur des extraits jamais utilisés pour régler (phase 4.4).

Compare plusieurs variantes de réglage avec exactement le même suivi : la détection et le suivi
tournent une seule fois par extrait (dossier `commun/`), puis chaque variante relance seulement
les étapes équipes et correction. Mesures identiques à la non-régression, plus le diagnostic des
équipes (vrais joueurs classés arbitres).

    .venv/bin/python scripts/valider_variantes.py --extraits 118576:0 128058:0 \\
        --variantes A=equipes.ecart_couleur:trajectoires B=equipes.ecart_couleur:images

Résultats : data/output/validation_variantes/<variante>/<extrait>/ et resultats.json.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnostic_equipes import par_joueur, resume  # noqa: E402

from scorefoot.config import RACINE, charger_config  # noqa: E402
from scorefoot.etapes import correction, equipes, suivi  # noqa: E402
from scorefoot.regression import DUREE_S, GT, Extrait, mesurer_dossier  # noqa: E402

SORTIE = RACINE / "data/output/validation_variantes"
COMMUNS = ["trajectoires.parquet", "resume.json"]
MESURES = ["corrige_IDF1", "corrige_IDR", "corrige_changements", "corrige_personnes_en_trop", "effectifs_ecart"]


def modifications(texte: str) -> dict:
    """« section.cle:valeur,section.cle:valeur » → {"section": {"cle": valeur}} (valeur JSON si possible)."""
    resultat = {}
    for morceau in filter(None, texte.split(",")):
        cle, valeur = morceau.split(":", 1)
        section, nom = cle.split(".")
        try:
            valeur = json.loads(valeur)
        except json.JSONDecodeError:
            pass
        resultat.setdefault(section, {})[nom] = valeur
    return resultat


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--extraits", nargs="+", required=True, help="séquence:début_s, par exemple 118576:0")
    a.add_argument("--variantes", nargs="+", required=True, help="nom=section.cle:valeur[,section.cle:valeur]")
    args = a.parse_args()
    variantes = dict(v.split("=", 1) for v in args.variantes)
    resultats = {}
    for texte in args.extraits:
        x = Extrait.depuis_texte(texte)
        commun = SORTIE / "commun" / f"{x.sequence}_t{x.debut_s:g}"
        cfg = charger_config()
        if not (commun / "trajectoires.parquet").exists():
            suivi.lancer(x.video, x.points_cles, commun, cfg, x.debut_s, DUREE_S, gt=GT, sequence=x.sequence,
                         sans_video=True)  # fmt: skip
        for nom, mods in variantes.items():
            dossier = SORTIE / nom / commun.name
            dossier.mkdir(parents=True, exist_ok=True)
            for f in COMMUNS:
                shutil.copy(commun / f, dossier / f)
            cfg_v = charger_config(modifications=modifications(mods))
            equipes.lancer(x.video, dossier, cfg_v, sans_video=True)
            correction.lancer(x.video, dossier, cfg_v, gt=GT, sequence=x.sequence, sans_video=True)
            m = mesurer_dossier(dossier) | resume(par_joueur(str(dossier), x.sequence))
            resultats.setdefault(nom, {})[x.nom] = m
            print("%-4s %-10s " % (nom, x.nom) + "  ".join("%s %s" % (k, m[k]) for k in MESURES), flush=True)
    for nom, par_extrait in resultats.items():
        moyenne = {k: round(sum(m[k] for m in par_extrait.values()) / len(par_extrait), 4) for k in MESURES}
        resultats[nom]["moyenne"] = moyenne
        print("%-4s moyenne    " % nom + "  ".join("%s %s" % (k, moyenne[k]) for k in MESURES))
    SORTIE.mkdir(parents=True, exist_ok=True)
    json.dump({"variantes": variantes, "resultats": resultats}, open(SORTIE / "resultats.json", "w"), indent=2,
              ensure_ascii=False)  # fmt: skip


if __name__ == "__main__":
    main()
