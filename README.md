# score-foot

Automatic analysis of football match videos filmed with a fixed tactical camera: player tracking, teams, then **per-player clips** and **tactical analysis**.

| | |
|---|---|
| Repository | [github.com/oumastmd/score-foot](https://github.com/oumastmd/score-foot) (public), branch `main` |
| Clone | `git clone https://github.com/oumastmd/score-foot.git` |
| Version | 0.1.0 (research prototype) |
| Environment | Apple Silicon Mac, Python 3.12 |
| Code license | **No open-source license is granted for now**: all rights reserved; the code is published for reading and to document the research |
| Last updated | December 21, 2026 |

> **Language note.** The documentation is in English. The command-line interface (`scorefoot telecharger`, `--debut`, ...), the configuration keys (`configs/defaut.toml`) and the code identifiers are still in French, because the project started in French. They are kept as they are in every example below.

> ⚠️ **License of one dependency**: detection research still uses Ultralytics YOLO11, under **AGPL-3.0**, which is incompatible with a closed commercial product. It is only a quality-control tool and is never part of the product pipeline (see [docs/12-yolo-quality-control.md](docs/12-yolo-quality-control.md)). See [docs/09-licenses.md](docs/09-licenses.md).

## Goal

From the video of a match, automatically produce, on the same player tracking:
- **module A, per-player clips**: each of their actions with the ball, from a few seconds before the reception to the pass, the shot or the loss of the ball;
- **module B, tactical analysis**: minimap, formation, block, pressing, physical data and a match report.

Version 1 features and work order: [docs/00-version-1.md](docs/00-version-1.md).

## Status on December 21, 2026

The code **detects and tracks the players**, **sorts them by team** (with goalkeepers and referees), **corrects the tracking** using jersey colors, smooths positions, then **produces one clip per player** (cropped on the player) from a list of actions. **The ball is not yet detected reliably**: for now the actions come from the official annotations of the dataset.

| Pipeline step | Status |
|---|---|
| Pitch calibration (pixels → meters) | ⚠️ With the key points **supplied by the dataset**; automatic calibration to do |
| Player detection and tracking | ⚠️ Target product pipeline: RF-DETR Medium on tiles (Apache 2.0) + C-BIoU, equivalent to the reference before phase 4. **The default configuration and the figures below still use the YOLO11m reference (AGPL, research only) with ByteTrack**; re-measuring RF-DETR + C-BIoU with the phase-4 corrections comes before switching |
| Teams, goalkeepers, referees from color | ✅ Correct headcounts on the tuning extracts, validated on extracts never used for tuning |
| Tracking correction, smoothed positions, speeds | ✅ Mean IDF1 **0.887** on 9 extracts; 0.70 to 0.79 on the 3 densest ones |
| Per-player clips (A1 to A3) | ✅ Cropped montage, identifier merging; "right player" criterion **79.2%** (target 80%) with annotated actions |
| Ball, possession, detected actions | ❌ Ball detection insufficient (27 to 50% of actions): see [docs/14](docs/14-research-and-results.md) |
| Tactical analysis (minimap, block, physical data, report) | ❌ To do |

**The complete approach, with the tests done, the figures and the reasons for each choice (including what was tried and discarded), is in [docs/14-research-and-results.md](docs/14-research-and-results.md).**

Code refactoring ([docs/10-refactoring-plan.md](docs/10-refactoring-plan.md)):

| Phase | Content | Status |
|---|---|---|
| 0 to 2 | Verified data, `scorefoot` package, configuration, data contracts, tests, non-regression | ✅ |
| 3 | Replace YOLO11 (AGPL) with RF-DETR (Apache 2.0), and the tracker | ⚠️ RF-DETR + C-BIoU chosen and equivalent before phase 4; default switch pending |
| 4 | Make teams and tracking reliable, validate on extracts never seen | ✅ IDF1 ≥ 0.90 reached on 6 of 9 extracts; Re-ID tried and discarded |
| 4.9 to 4.13 | Module A (clips), ball | ⚠️ Clips ✅; ball unsolved |
| 5 | Train our own detector (ball) | ⏳ First attempt done (TeamTrack), to be continued |

## Current results

IDF1 after correction, per 30-second extract of **SoccerTrack v2** (5 tuning extracts and 4 never used for tuning), compared with the annotations (IoU ≥ 0.5). Detections: YOLO11m reference with ByteTrack (current default configuration):

| Extract | IDF1 | | Extract | IDF1 |
|---|---|---|---|---|
| 117093, 0:00 | 0.992 | | 118576, 0:00 *(validation)* | 0.793 |
| 118576, 2:00 *(validation)* | 0.968 | | 118575, 0:00 | 0.785 |
| 128058, 0:00 *(validation)* | 0.972 | | 128058, 2:00 *(validation)* | 0.695 |
| 128057, 0:00 | 0.955 | | 117093, 2:00 | 0.869 |
| 132877, 0:00 | 0.955 | | **Mean of the 9** | **0.887** |

What these figures show:
- **Detection is good** (98 to 99% recall on tiles); identity degrades in tight groups (set pieces).
- **The attempts to repair player identity** (motion continuity, appearance Re-ID) **brought nothing** once measured: details and reasons in [docs/14](docs/14-research-and-results.md).
- **Compute time** (Mac, MPS GPU): about 0.3 s per image for tiled detection; a few seconds for the rest.

Detailed analyses: [docs/07-test-video-analysis.md](docs/07-test-video-analysis.md) and [docs/00-version-1.md](docs/00-version-1.md).

## Installation

Apple Silicon Mac (detection uses the Mac GPU, setting `peripherique = "mps"` in `configs/defaut.toml`), **Python 3.12**.

```bash
git clone https://github.com/oumastmd/score-foot.git
cd score-foot
python3.12 -m venv .venv
.venv/bin/pip install -e ".[detection,recherche,dev]"
```

- The core of the package only has permissively licensed dependencies. `detection` adds RF-DETR (Apache 2.0) and PyTorch; `recherche` (research) adds Ultralytics YOLO (⚠️ AGPL-3.0, research only); `dev` adds pytest, ruff and the `hf` tool.
- Versions are pinned in [pyproject.toml](pyproject.toml).
- ffmpeg comes from the `imageio-ffmpeg` package, with no system installation.
- YOLO weights are downloaded automatically into `models/` on first run.

## Test data

**SoccerTrack v2** (CC BY 4.0 license, commercial use allowed with attribution, see [CREDITS.md](CREDITS.md)): university matches filmed by a fixed panoramic camera, 4096×1080 at 25 fps. The videos and annotations are **not in this repository**.

```bash
.venv/bin/hf auth login              # once: the key points are on a gated repository
.venv/bin/scorefoot telecharger      # about 1.2 GB; resumes after an interruption; --verifier only checks
```

The 9 files and their SHA-256 hashes are listed in [tests/regression/donnees.json](tests/regression/donnees.json). Provenance of each resource: [docs/09-licenses.md](docs/09-licenses.md).

## Usage

```bash
.venv/bin/scorefoot -v pipeline \
    --video data/raw/soccertrack_v2/videos/117093.mp4 \
    --points-cles data/raw/soccertrack_v2_officiel/raw/117093/117093_keypoints.json \
    --debut 0 --duree 30 --dossier data/output/essai_117093 \
    --gt data/raw/soccertrack_v2/annotations/boxes.parquet --sequence 117093
```

`pipeline` chains the three steps; you can also run them one by one with `scorefoot suivi` (tracking), `scorefoot equipes` (teams) and `scorefoot correction`. Common options: `--config` (another settings file), `--sans-video` (no annotated video). Without `--gt`, there is no evaluation. All settings are in [configs/defaut.toml](configs/defaut.toml), with their unit and the measurement that justifies them.

Outputs in the folder:

| File | Step | Content |
|---|---|---|
| `detections_<model>.parquet` + `.json` | tracking | Raw cached detections (one file per detector), with the settings that produced them. `--recalculer` reruns detection |
| `trajectoires.parquet` | tracking | Positions in pixels and meters of each track |
| `resume.json` | tracking | Calibration error, accuracy measures, compute time |
| `suivi.mp4`, `apercu_milieu.jpg` | tracking | Annotated video: kept players in color, discarded people in gray |
| `equipes.parquet`, `resume_equipes.json` | teams | Team, role, color and purity of each track |
| `equipes_planche.jpg` | teams | One thumbnail per track, sorted by class |
| `equipes.mp4`, `equipes_apercu.jpg` | teams | Blue for team A, red for team B, yellow for referees |
| `trajectoires_corrigees.parquet`, `resume_correction.json` | correction | Corrected tracks, numbered from 1, without referees; cuts, re-links, evaluation |
| `suivi_corrige.mp4`, `suivi_corrige_apercu.jpg` | correction | Video of the corrected tracking |
| `manifest.json` | all | Commit, settings, versions, input hashes and duration of each step |

### Campaigns: locally or on Kaggle (GPU)

Heavy processing (full non-regression, detector bench, tracker comparison, quality control, ball detector training) is grouped into **campaigns**, run by the same code on the Mac and on a Kaggle GPU:

```bash
.venv/bin/scorefoot campagne --ou local --rapide          # check in a few minutes
.venv/bin/scorefoot campagne --ou kaggle --etapes banc trackers
.venv/bin/scorefoot campagne etat
.venv/bin/scorefoot campagne recuperer                     # results in data/campagnes/
```

On Kaggle, the Mac sends the code of the exact commit into a private dataset (Kaggle never accesses GitHub); the notebook installs the same versions and writes light results into `/kaggle/working/`. Setup: [docs/13-kaggle.md](docs/13-kaggle.md).

## Tests

```bash
.venv/bin/pytest                          # 118 unit and integration tests: about 3 s
.venv/bin/pytest -m regression            # video non-regression on the 5 extracts: about 1 min
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
```

| Folder | Content |
|---|---|
| `tests/unitaires/` | Each calculation function, on made-up data whose result is known. Includes team classification, clips, action alignment and the ball |
| `tests/integration/` | The whole pipeline on a synthetic video generated by the test, with a fake detector |
| `tests/regression/` | The 5 SoccerTrack v2 extracts: 8 measures per extract, compared with `reference.json` with a tolerance |

**Rule**: every pipeline change passes these three commands before being committed. A measure that degrades on a single extract blocks the change. If a measure improves, record the new reference with `scorefoot regression --mettre-a-jour` in the same commit, explaining why.

The detection cache of the 5 extracts is built once with `.venv/bin/scorefoot regression --complet` (10 to 12 min). `SCOREFOOT_CONFIG=other.toml .venv/bin/pytest` runs the tests with another settings file.

## Code organization

One Python package, `src/scorefoot/`, and one command: `scorefoot`. Detailed architecture: [docs/08-code-architecture.md](docs/08-code-architecture.md).

| Folder | Content |
|---|---|
| `src/scorefoot/geometrie/` | Pixel ↔ meter calibration |
| `src/scorefoot/detection/` | Detector interface, YOLO (research), detection cache |
| `src/scorefoot/suivi/` | Pitch filter, trackers, color-based correction (cut and re-link), smoothing |
| `src/scorefoot/equipes/` | Jersey color, team classification, goalkeepers, referees |
| `src/scorefoot/evaluation/` | Accuracy measures (recall, IDR, IDF1, identifier changes) |
| `src/scorefoot/etapes/` | The three pipeline steps: read, compute, write |
| `src/scorefoot/actions/`, `src/scorefoot/clips/` | Module A: annotated actions aligned on our clips, windows, ffmpeg montage, identifier merging |
| `src/scorefoot/ballon/` | Ball: temporal tracking, training set and training of a ball detector |
| `src/scorefoot/campagne/` | Campaigns on the Mac and on Kaggle |
| `src/scorefoot/visu/` | Annotated videos and thumbnail sheets |
| `src/scorefoot/schemas.py` | Data contracts checked between steps |
| `src/scorefoot/manifest.py` | `manifest.json`: code, settings, versions and inputs of each run |
| `src/scorefoot/regression.py`, `donnees.py`, `cli.py` | Non-regression, data download, command line |
| `scripts/` | Research: one script per experiment (detector and tracker comparison, identity diagnostics, Re-ID, ball, criterion A) |

## Documentation

| File | Content |
|---|---|
| [docs/00-version-1.md](docs/00-version-1.md) | Version 1 features, status, success criteria, work order |
| [docs/01-product-idea.md](docs/01-product-idea.md) | Idea of the two modules, targets, competitors, pricing model |
| [docs/02-technical-architecture.md](docs/02-technical-architecture.md) | Pipeline of the complete product |
| [docs/05-data-resources.md](docs/05-data-resources.md) | Test video datasets |
| [docs/06-status-and-next-steps.md](docs/06-status-and-next-steps.md) | Project log |
| [docs/07-test-video-analysis.md](docs/07-test-video-analysis.md) | Analyses and measurements on the test videos |
| [docs/08-code-architecture.md](docs/08-code-architecture.md) | Code architecture and test strategy |
| [docs/09-licenses.md](docs/09-licenses.md) | License register and log of resources actually used |
| [docs/10-refactoring-plan.md](docs/10-refactoring-plan.md) | Refactoring plan by phases, with end criteria |
| [docs/11-gpu-cloud.md](docs/11-gpu-cloud.md) | Cloud GPUs for training: prices and offers compared |
| [docs/12-yolo-quality-control.md](docs/12-yolo-quality-control.md) | YOLO as an internal quality-control tool: rules and alerts |
| [docs/13-kaggle.md](docs/13-kaggle.md) | Campaigns on Kaggle or locally: commands, notebooks, setup |
| [docs/14-research-and-results.md](docs/14-research-and-results.md) | **The research carried out: tests, figures, choices and reasons, discarded attempts** |
| [docs/later/](docs/later/) | SaaS version (outside version 1): costs, legal |

## Credits

Test data: SoccerTrack v2, Atom Scott et al., [arXiv:2508.01802](https://arxiv.org/abs/2508.01802), license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Details in [CREDITS.md](CREDITS.md).
