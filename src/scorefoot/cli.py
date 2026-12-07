"""Interface en ligne de commande : `scorefoot <commande>`.

Commandes :
  suivi        détection (ou cache) + suivi sur un extrait de vidéo
  equipes      équipes, gardiens et arbitres
  correction   correction du suivi par la couleur
  pipeline     les trois étapes à la suite
  regression   test de non-régression sur les extraits de référence
  campagne    traitements lourds, en local ou sur Kaggle (GPU) : lancer, etat, recuperer, preparer
  telecharger  télécharge et vérifie les données de test

Toutes les commandes acceptent --config (par défaut configs/defaut.toml).
"""

from __future__ import annotations

import argparse
import logging
import sys

from scorefoot.config import charger_config


def _commun(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="fichier de configuration TOML (par défaut configs/defaut.toml)")
    p.add_argument("--sans-video", action="store_true", help="n'écrit pas les vidéos annotées")


def _video_dossier(p: argparse.ArgumentParser) -> None:
    p.add_argument("--video", required=True)
    p.add_argument("--dossier", required=True, help="dossier des sorties")


def _evaluation(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gt", help="annotations de référence (boxes.parquet de SoccerTrack v2)")
    p.add_argument("--sequence", help="identifiant de la séquence dans les annotations")


def _suivi(p: argparse.ArgumentParser) -> None:
    p.add_argument("--points-cles", required=True, help="points clés du terrain (calibration)")
    p.add_argument("--debut", type=float, default=0.0, help="début de l'extrait, en secondes")
    p.add_argument("--duree", type=float, default=30.0, help="durée de l'extrait, en secondes")
    p.add_argument("--recalculer", action="store_true", help="ignore le cache des détections")


def construire_parseur() -> argparse.ArgumentParser:
    a = argparse.ArgumentParser(prog="scorefoot", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument("-v", "--verbeux", action="store_true")
    sous = a.add_subparsers(dest="commande", required=True)

    p = sous.add_parser("suivi", help="détection et suivi")
    _video_dossier(p), _suivi(p), _evaluation(p), _commun(p)
    p = sous.add_parser("equipes", help="équipes, gardiens et arbitres")
    _video_dossier(p), _commun(p)
    p = sous.add_parser("correction", help="correction du suivi par la couleur")
    _video_dossier(p), _evaluation(p), _commun(p)
    p = sous.add_parser("pipeline", help="suivi, équipes et correction à la suite")
    _video_dossier(p), _suivi(p), _evaluation(p), _commun(p)

    p = sous.add_parser("clips", help="un montage par joueur à partir d'un fichier d'actions")
    p.add_argument("--video", required=True)
    p.add_argument("--actions", required=True, help="JSON : liste de {joueur, image, type}")
    p.add_argument("--sortie", required=True, help="dossier des montages")
    p.add_argument("--correspondance", help="JSON : fusions d'identifiants et noms des joueurs")
    p.add_argument("--trajectoires", help="trajectoires_corrigees.parquet : le joueur est suivi et entouré")
    p.add_argument("--mode", choices=["panorama", "surligne", "recadre"], help="remplace clips.mode (configuration)")
    p.add_argument("--config", help="fichier de configuration TOML (par défaut configs/defaut.toml)")

    p = sous.add_parser("regression", help="test de non-régression")
    p.add_argument("extraits", nargs="*", help="extraits sequence:debut (par défaut : les 5 de référence)")
    p.add_argument("--complet", action="store_true", help="relance aussi la détection (lent)")
    p.add_argument("--mettre-a-jour", action="store_true", help="enregistre les mesures comme nouvelle référence")
    p.add_argument("--config")

    p = sous.add_parser("campagne", help="traitements lourds : en local ou sur Kaggle (GPU)")
    p.add_argument("action", choices=["lancer", "etat", "recuperer", "preparer"], nargs="?", default="lancer",
                   help="preparer : Kaggle, une fois (points clés, notebook de données)")  # fmt: skip
    p.add_argument("--ou", choices=["local", "kaggle"], default="local", help="où exécuter (par défaut : local)")
    p.add_argument("--etapes", nargs="*", help="tests, donnees, reference, banc, trackers, qualite (défaut : toutes)")
    p.add_argument("--rapide", action="store_true", help="vérification courte : 1 extrait, peu d'images")
    p.add_argument("--attendre", action="store_true", help="Kaggle : attendre la fin puis récupérer les résultats")
    p.add_argument("--peripherique", default="mps", help="local : mps, cpu ou cuda")
    p.add_argument("--source", choices=["github", "dataset"], default="github",
                   help="Kaggle : code du commit poussé, par git archive (défaut), ou copie de travail")  # fmt: skip
    p.add_argument("--accelerateur", default="NvidiaTeslaT4",
                   help="Kaggle : machine_shape (NvidiaTeslaT4 = GPU T4 x2, le seul GPU de Kaggle)")  # fmt: skip

    p = sous.add_parser("telecharger", help="télécharge et vérifie les données de test")
    p.add_argument("--verifier", action="store_true", help="vérifie sans télécharger")
    return a


def main(argv: list[str] | None = None) -> int:
    args = construire_parseur().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbeux else logging.WARNING, format="%(levelname)s %(name)s : %(message)s"
    )

    if args.commande == "campagne":
        from scorefoot.campagne import kaggle, local

        if args.action == "etat":
            print(kaggle.etat())
        elif args.action == "recuperer":
            kaggle.recuperer()
        elif args.action == "preparer":
            kaggle.preparer(args.source)
        elif args.ou == "local":
            local.lancer(args.etapes, args.rapide, args.peripherique)
        else:
            kaggle.lancer(args.etapes, args.rapide, args.source, args.accelerateur)
            if args.attendre:
                print(kaggle.attendre())
                kaggle.recuperer()
        return 0

    if args.commande == "telecharger":
        from scorefoot import donnees

        return 1 if donnees.executer(args.verifier) else 0

    cfg = charger_config(args.config, {"clips": {"mode": args.mode}} if getattr(args, "mode", None) else None)
    if args.commande == "clips":
        import pandas as pd

        from scorefoot.clips.produire import lire_actions, produire

        trajectoires = pd.read_parquet(args.trajectoires) if args.trajectoires else None
        produire(args.video, lire_actions(args.actions), args.sortie, cfg, args.correspondance, trajectoires)
        return 0
    if args.commande == "regression":
        from scorefoot import regression

        return regression.executer(cfg, args.extraits, args.complet, args.mettre_a_jour)

    from scorefoot.etapes import correction, equipes, suivi

    if args.commande in ("suivi", "pipeline"):
        suivi.lancer(
            args.video,
            args.points_cles,
            args.dossier,
            cfg,
            args.debut,
            args.duree,
            gt=args.gt,
            sequence=args.sequence,
            recalculer=args.recalculer,
            sans_video=args.sans_video,
        )
    if args.commande in ("equipes", "pipeline"):
        equipes.lancer(args.video, args.dossier, cfg, sans_video=args.sans_video)
    if args.commande in ("correction", "pipeline"):
        correction.lancer(args.video, args.dossier, cfg, gt=args.gt, sequence=args.sequence, sans_video=args.sans_video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
