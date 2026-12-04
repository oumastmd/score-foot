"""Interface en ligne de commande : `scorefoot <commande>`.

Commandes :
  suivi        détection (ou cache) + suivi sur un extrait de vidéo
  equipes      équipes, gardiens et arbitres
  correction   correction du suivi par la couleur
  pipeline     les trois étapes à la suite
  regression   test de non-régression sur les extraits de référence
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

    p = sous.add_parser("regression", help="test de non-régression")
    p.add_argument("extraits", nargs="*", help="extraits sequence:debut (par défaut : les 5 de référence)")
    p.add_argument("--complet", action="store_true", help="relance aussi la détection (lent)")
    p.add_argument("--mettre-a-jour", action="store_true", help="enregistre les mesures comme nouvelle référence")
    p.add_argument("--config")

    p = sous.add_parser("telecharger", help="télécharge et vérifie les données de test")
    p.add_argument("--verifier", action="store_true", help="vérifie sans télécharger")
    return a


def main(argv: list[str] | None = None) -> int:
    args = construire_parseur().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbeux else logging.WARNING, format="%(levelname)s %(name)s : %(message)s"
    )

    if args.commande == "telecharger":
        from scorefoot import donnees

        return 1 if donnees.executer(args.verifier) else 0

    cfg = charger_config(args.config)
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
