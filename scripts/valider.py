"""Enchaîne suivi, équipes et correction sur plusieurs extraits, puis résume les résultats.

Chaque extrait s'écrit `sequence:debut` (début en secondes). Les vidéos doivent être dans
data/raw/soccertrack_v2/videos/ et les points clés dans data/raw/soccertrack_v2_officiel/raw/.
Les sorties vont dans data/output/validation/<sequence>_t<debut>/.

Usage (depuis la racine du dépôt) :
    .venv/bin/python -I scripts/valider.py 117093:0 117093:120 118575:0 128057:0 132877:0
    .venv/bin/python -I scripts/valider.py --sans-suivi ...   # réutilise trajectoires.parquet
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
PY = str(RACINE / ".venv/bin/python")
GT = "data/raw/soccertrack_v2/annotations/boxes.parquet"


def lancer(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("Échec : %s\n%s" % (" ".join(cmd), r.stderr[-2000:]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("extraits", nargs="+")
    a.add_argument("--duree", type=float, default=30)
    a.add_argument("--sans-suivi", action="store_true", help="ne relance pas la détection (la plus longue)")
    args = a.parse_args()

    lignes = []
    for extrait in args.extraits:
        seq, debut = extrait.split(":")
        video = "data/raw/soccertrack_v2/videos/%s.mp4" % seq
        sortie = "data/output/validation/%s_t%s" % (seq, debut)
        print("== %s (début %s s)" % (seq, debut), flush=True)
        if not args.sans_suivi:
            lancer([PY, "-I", "../scripts/prototype_suivi.py", "--video", "../" + video,
                    "--keypoints", "../data/raw/soccertrack_v2_officiel/raw/%s/%s_keypoints.json" % (seq, seq),
                    "--debut", debut, "--duree", str(args.duree), "--sortie", "../" + sortie,
                    "--gt", "../" + GT, "--sequence", seq], RACINE / "models")
        lancer([PY, "-I", "scripts/equipes.py", "--video", video, "--dossier", sortie], RACINE)
        lancer([PY, "-I", "scripts/correction_suivi.py", "--video", video, "--dossier", sortie,
                "--gt", GT, "--sequence", seq, "--sans-video"], RACINE)

        suivi = json.load(open(RACINE / sortie / "resume.json"))
        eq = json.load(open(RACINE / sortie / "resume_equipes.json"))
        corr = json.load(open(RACINE / sortie / "resume_correction.json"))
        brut, fin = corr["evaluation"]["1_suivi_brut"], corr["evaluation"]["4_decoupe_et_recollage"]
        presents = eq["presents_par_image_mediane"]
        lignes.append({
            "extrait": "%s @%ss" % (seq, debut),
            "calib_m": round(suivi["calibration_erreur_moyenne_m"], 2),
            "rappel_det": round(brut["rappel_detection"], 3),
            "par_image_A": "%d+%d" % (presents.get("A/joueur", 0), presents.get("A/gardien", 0)),
            "par_image_B": "%d+%d" % (presents.get("B/joueur", 0), presents.get("B/gardien", 0)),
            "arbitres_par_image": presents.get("arbitre/arbitre", 0) + presents.get("arbitre/arbitre_assistant", 0),
            "coupes": len(corr["coupes"]), "recollages": len(corr["recollages"]),
            "IDR_avant": round(brut["rappel_identite_IDR"], 3), "IDR_apres": round(fin["rappel_identite_IDR"], 3),
            "IDF1_avant": round(brut["IDF1_toutes_personnes"], 3), "IDF1_apres": round(fin["IDF1_toutes_personnes"], 3),
            "trop_avant": round(brut["personnes_en_trop_par_image"], 2), "trop_apres": round(fin["personnes_en_trop_par_image"], 2),
            "traj_avant": corr["trajectoires_avant"], "traj_apres": corr["trajectoires_apres"],
        })
    Path(RACINE / "data/output/validation").mkdir(parents=True, exist_ok=True)
    json.dump(lignes, open(RACINE / "data/output/validation/resume_validation.json", "w"), indent=2, ensure_ascii=False)
    cles = list(lignes[0])
    print(" | ".join(cles))
    for l in lignes:
        print(" | ".join(str(l[k]) for k in cles))


if __name__ == "__main__":
    main()
