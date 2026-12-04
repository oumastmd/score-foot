"""Test de non-régression vidéo : relance le pipeline sur les extraits de référence et
compare les mesures à tests/regression/reference.json.

Pour chaque extrait : suivi (à partir du cache des détections), équipes, correction du
suivi, puis évaluation par rapport aux annotations. Une mesure qui se dégrade au-delà de
sa tolérance sur un seul extrait fait échouer le test (code de sortie 1).

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/regression.py                  # compare à la référence
    .venv/bin/python -I scripts/regression.py --mettre-a-jour  # enregistre les mesures comme nouvelle référence
    .venv/bin/python -I scripts/regression.py --complet        # relance aussi la détection (lent)

Prérequis : scripts/telecharger_donnees.py (vidéos, annotations, points clés).
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
PY = str(RACINE / ".venv/bin/python")
REFERENCE = RACINE / "tests/regression/reference.json"
GT = "data/raw/soccertrack_v2/annotations/boxes.parquet"
EXTRAITS = ["117093:0", "117093:120", "118575:0", "128057:0", "132877:0"]

# Mesures contrôlées : sens (+1 : plus haut = mieux, -1 : plus bas = mieux) et tolérance.
MESURES = {
    "detection_rappel":              (+1, 0.002),
    "suivi_brut_IDF1":               (+1, 0.002),
    "effectifs_ecart":               (-1, 0),
    "corrige_IDR":                   (+1, 0.002),
    "corrige_IDF1":                  (+1, 0.002),
    "corrige_changements":           (-1, 0),
    "corrige_personnes_en_trop":     (-1, 0.01),
    "corrige_identifiants_par_joueur": (-1, 0.01),
}
# Mesures affichées pour comprendre, mais pas contrôlées.
INFOS = ["effectifs", "coupes", "recollages", "trajectoires_corrigees"]


def lancer(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("Échec : %s\n%s" % (" ".join(cmd), r.stderr[-3000:]))


def mesurer(extrait, complet):
    seq, debut = extrait.split(":")
    video = "data/raw/soccertrack_v2/videos/%s.mp4" % seq
    sortie = "data/output/validation/%s_t%s" % (seq, debut)
    if not complet and not (RACINE / sortie / "detections.parquet").exists():
        sys.exit("Pas de cache de détections pour %s : lancer d'abord avec --complet." % extrait)
    suivi = [PY, "-I", "../scripts/prototype_suivi.py", "--video", "../" + video,
             "--keypoints", "../data/raw/soccertrack_v2_officiel/raw/%s/%s_keypoints.json" % (seq, seq),
             "--debut", debut, "--duree", "30", "--sortie", "../" + sortie,
             "--gt", "../" + GT, "--sequence", seq, "--sans-video"]
    lancer(suivi + (["--recalculer"] if complet else []), RACINE / "models")
    lancer([PY, "-I", "scripts/equipes.py", "--video", video, "--dossier", sortie, "--sans-video"], RACINE)
    lancer([PY, "-I", "scripts/correction_suivi.py", "--video", video, "--dossier", sortie,
            "--gt", GT, "--sequence", seq, "--sans-video"], RACINE)

    s = json.load(open(RACINE / sortie / "resume.json"))
    e = json.load(open(RACINE / sortie / "resume_equipes.json"))
    c = json.load(open(RACINE / sortie / "resume_correction.json"))
    brut, fin = c["evaluation"]["1_suivi_brut"], c["evaluation"]["4_decoupe_et_recollage"]
    p = e["presents_par_image_mediane"]
    effectifs = {"A": [p.get("A/joueur", 0), p.get("A/gardien", 0)], "B": [p.get("B/joueur", 0), p.get("B/gardien", 0)],
                 "arbitres": p.get("arbitre/arbitre", 0)}
    ecart = (abs(effectifs["A"][0] - 10) + abs(effectifs["A"][1] - 1) + abs(effectifs["B"][0] - 10)
             + abs(effectifs["B"][1] - 1) + abs(effectifs["arbitres"] - 1))
    return {
        "detection_rappel": round(s["evaluation_apres_filtre"]["rappel_detection"], 4),
        "suivi_brut_IDF1": round(brut["IDF1_toutes_personnes"], 4),
        "effectifs_ecart": ecart,
        "corrige_IDR": round(fin["rappel_identite_IDR"], 4),
        "corrige_IDF1": round(fin["IDF1_toutes_personnes"], 4),
        "corrige_changements": fin["changements_identifiant"],
        "corrige_personnes_en_trop": round(fin["personnes_en_trop_par_image"], 4),
        "corrige_identifiants_par_joueur": round(fin["identifiants_par_joueur_moyenne"], 4),
        "effectifs": effectifs,
        "coupes": len(c["coupes"]),
        "recollages": len(c["recollages"]),
        "trajectoires_corrigees": c["trajectoires_apres"],
    }


def commit_courant():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + (" (modifications non commitées)" if dirty else "")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--mettre-a-jour", action="store_true", help="enregistre les mesures comme nouvelle référence")
    a.add_argument("--complet", action="store_true", help="relance aussi la détection YOLO")
    a.add_argument("extraits", nargs="*", default=EXTRAITS)
    args = a.parse_args()

    resultats = {}
    for x in args.extraits:
        print("== %s" % x, flush=True)
        resultats[x] = mesurer(x, args.complet)

    if args.mettre_a_jour:
        json.dump({"date": date.today().isoformat(), "commit": commit_courant(),
                   "tolerances": {k: {"sens": "plus haut = mieux" if s > 0 else "plus bas = mieux", "tolerance": t}
                                  for k, (s, t) in MESURES.items()},
                   "extraits": resultats}, open(REFERENCE, "w"), indent=2, ensure_ascii=False)
        print("Référence enregistrée dans %s" % REFERENCE.relative_to(RACINE))
        return

    if not REFERENCE.exists():
        sys.exit("Pas de référence : lancer avec --mettre-a-jour.")
    ref = json.load(open(REFERENCE))["extraits"]
    degradations, ameliorations = [], []
    for x, m in resultats.items():
        if x not in ref:
            print("  %s : absent de la référence" % x)
            continue
        for k, (sens, tol) in MESURES.items():
            avant, apres = ref[x][k], m[k]
            delta = (apres - avant) * sens
            etat = "=" if delta == 0 else ("mieux" if delta > 0 else ("PIRE" if -delta > tol else "≈ (tolérance)"))
            if etat == "PIRE":
                degradations.append((x, k, avant, apres))
            elif etat == "mieux":
                ameliorations.append((x, k, avant, apres))
            print("  %-34s %10s → %-10s %s" % (k, avant, apres, etat))
        for k in INFOS:
            if ref[x].get(k) != m[k]:
                print("  (info) %-27s %s → %s" % (k, ref[x].get(k), m[k]))

    print()
    if degradations:
        print("❌ RÉGRESSION sur %d mesure(s) :" % len(degradations))
        for x, k, avant, apres in degradations:
            print("   %s  %s : %s → %s" % (x, k, avant, apres))
        sys.exit(1)
    if ameliorations:
        print("✅ Aucune régression. %d mesure(s) améliorée(s) : mettre à jour la référence avec --mettre-a-jour "
              "dans le même commit, en expliquant pourquoi." % len(ameliorations))
    else:
        print("✅ Aucune régression : mesures identiques à la référence.")


if __name__ == "__main__":
    main()
