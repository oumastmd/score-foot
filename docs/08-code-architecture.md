# Code architecture (target)

This document describes **how the code should be organized** to be clean, testable and reliable. It complements [02-technical-architecture.md](02-technical-architecture.md), which describes the product pipeline. The move from the current state to this target follows [10-refactoring-plan.md](10-refactoring-plan.md). (The code base uses French names for modules, functions and settings, because the project started in French.)

## Principles

1. **One Python package, not scripts.** The code lives in `src/scorefoot/`. The former scripts become commands of a single command-line interface.
2. **The core neither reads nor writes files.** Calculation functions receive arrays or objects and return arrays or objects. Reading and writing (video, Parquet, JSON) are isolated in `io/`. This is what makes unit tests possible without a video.
3. **One step = one responsibility = one output file.** Each pipeline step reads the outputs of the previous step and writes its own. A step can be rerun alone.
4. **Explicit data contracts.** Every file exchanged between steps has a schema (columns, types, units), checked at writing and at reading. A missing column or one in pixels instead of meters must make the pipeline fail right away, not three steps later.
5. **All thresholds in the configuration.** No magic number in the code. Each threshold has a name, a unit, a default value and the measurement that justified it (which extract, which date).
6. **Determinism and traceability.** Same video + same configuration + same code version = same results. Each run writes a `manifest.json`: git commit, complete configuration, library versions, video hash, duration of each step.
7. **The detector is replaceable.** The rest of the pipeline only depends on a `Detecteur` interface. Changing model (Ultralytics → RF-DETR) touches a single file.
8. **No AGPL or non-commercial dependency** in the product: see [09-licenses.md](09-licenses.md).

## Tree

Real state after phase 1 of the refactoring (December 4, 2026); the module A, ball and campaign folders were added later. Folders marked "later" will arrive with their features.

```
score-foot/
├── pyproject.toml              # package, pinned dependencies (core / research / dev), pytest, ruff
├── configs/
│   └── defaut.toml             # all thresholds, with unit and justification
├── src/scorefoot/
│   ├── config.py               # configuration loading; unknown or missing key = error
│   ├── schemas.py              # data contracts between steps, checked at writing and at reading
│   ├── manifest.py             # traceability of each run (manifest.json)
│   ├── cli.py                  # `scorefoot` command: suivi, equipes, correction, pipeline, clips, regression, campagne, telecharger
│   ├── regression.py           # non-regression test on the reference extracts
│   ├── donnees.py              # download and SHA-256 verification of the test data
│   ├── etapes/                 # the pipeline steps: reading, calculation, writing, manifest
│   │   ├── suivi.py
│   │   ├── equipes.py
│   │   └── correction.py
│   ├── io/
│   │   ├── video.py            # video information, ffmpeg writing
│   │   └── soccertrack.py      # annotations of the test dataset
│   ├── geometrie/
│   │   └── calibration.py      # pixels ↔ meters (spline; later homography)
│   ├── detection/
│   │   ├── interface.py        # Detecteur: image → boxes, scores, classes
│   │   ├── cache.py            # detection cache, refused if the settings changed
│   │   ├── rfdetr.py           # RF-DETR on tiles (Apache 2.0)
│   │   └── yolo_ultralytics.py # research only (AGPL)
│   ├── suivi/
│   │   ├── filtres.py          # pitch filter, track filter
│   │   ├── en_ligne.py         # online trackers (`supervision`, `trackers`)
│   │   ├── correction.py       # cut at swaps, re-link, renumbering
│   │   └── lissage.py          # smoothed positions and speeds
│   ├── equipes/
│   │   ├── couleur.py          # jersey color of a box
│   │   └── classement.py       # teams, goalkeepers, referees, purity
│   ├── evaluation/
│   │   └── metriques.py        # IoU, Hungarian matching, recall, IDR, IDF1, changes
│   ├── actions/                # annotated actions aligned on our clips (module A)
│   ├── clips/                  # module A: windows, ffmpeg montage, identifier mapping
│   ├── ballon/                 # ball: temporal tracking, training set, training
│   ├── campagne/               # campaigns on the Mac and on Kaggle
│   ├── visu/
│   │   └── annotations.py      # annotated videos, thumbnail sheet (no calculation)
│   ├── possession/             # later
│   └── tactique/               # module B, later
├── tests/
│   ├── unitaires/              # fast, no video, no GPU
│   ├── integration/            # synthetic video and fake detector
│   └── regression/             # donnees.json (hashes) and reference.json (expected measures)
├── scripts/                    # one-off research, outside the package (one script per experiment)
└── docs/
```

Splitting principle: **`etapes/` is the only place that reads and writes files** (with `io/`, `visu/` and `manifest.py`). The calculation modules (`geometrie`, `suivi`, `equipes`, `evaluation`) receive and return arrays: this is what allows testing them without a video.

## Data contracts between steps

| File | Step that writes it | Main columns | Units |
|---|---|---|---|
| `detections.parquet` | detection | `frame`, `x1`, `y1`, `x2`, `y2`, `conf`, `classe` | pixels |
| `trajectoires.parquet` | online tracking + filters | `frame`, `track_id`, box, `X_m`, `Y_m`, `garde` | pixels and meters |
| `couleurs.parquet` | jersey color | `frame`, `track_id`, `L`, `a`, `b` | OpenCV Lab (0-255) |
| `equipes.parquet` | classification | `track_id`, `equipe`, `role`, `distance`, `purete` | typical deviations |
| `trajectoires_corrigees.parquet` | cut + re-link | `frame`, `track_id`, `equipe`, `role`, box, `X_m`, `Y_m`, `X_lisse`, `Y_lisse`, `vitesse_m_s` | pixels and meters |
| `manifest.json` | each run | commit, configuration, versions, hashes, durations | |

**Detection is cached.** It is the slowest step: about 2 minutes for 30 s of video on the Mac, against a few seconds for all the following ones. The steps after detection are rerun from `detections.parquet`, which allows iterating and testing in a few seconds.

## Architecture of the reliable tracking

Tracking is done in two stages: **online**, image by image, then **offline**, over the whole match. As the video is processed afterwards, the future can be used to correct the past.

```
Detections (pixels)
  │
  ▼  [1] Pitch filter: feet within 6 m of the lines (calibration)
  │
  ▼  [2] Online tracking: ByteTrack, OC-SORT or C-BIoU (`trackers`, Apache 2.0)
  │      → short but reliable track pieces
  │
  ▼  [3] Track filter: minimum duration, share of time on the pitch
  │
  ▼  [4] Positions in meters, smoothed
  │
  ▼  [5] Jersey color → team, goalkeeper, referee per piece
  │
  ▼  [6] Color consistency: a clear switch to the opponent → cut
  │
  ▼  [7] Global re-link: optimal assignment of ends to starts
  │      (same team, reachable time and distance)
  │
  ▼  [8] Appearance Re-ID and numbers (OCR) for swaps between teammates and
         long absences: tried and discarded for version 1 (see 14-research-and-results.md)
```

Design rule: **better to cut too much than to merge wrongly.** A track cut in two is re-linked at step 7. Two players merged into the same track produce false clips and false statistics, and this is much harder to undo.

## Code quality

- **Formatting and static analysis**: `ruff` (format + lint), run before every commit.
- **Typing**: type annotations on all public functions.
- **Logging**: `logging` module, no `print` in the package.
- **Errors**: explicit exceptions, with a message that says what to do. Never a silent error.
- **Docstrings in French**: what the function does, its units, its assumptions.
- **Pinned dependencies** in `pyproject.toml`; Python 3.12 (the targeted Apache libraries require Python ≥ 3.10).

## Test strategy

### 1. Unit tests (`tests/unitaires/`, a few seconds, at every change)

Each calculation function is tested on made-up data, with a result known in advance. Examples:

| Module | Example of test |
|---|---|
| `geometrie/calibration` | a known grid of points: the round trip pixels → meters → pixels returns to the starting point within 1 px |
| `equipes/couleur` | a blue box on a green background: the grass is removed and the color found is blue |
| `equipes/classement` | 10 blue tracks, 10 white, 1 black, 1 yellow near a goal: the expected roles come out |
| `suivi/correction` | a series of scores with a clear switch at image 100: the cut falls at image 100 ± 2; a weak dip does not cut |
| `suivi/recollage` | two pieces that follow each other at the same place are re-linked; two pieces too far apart are not |
| `suivi/lissage` | an isolated jump is removed by the median; a motionless player's jitter is divided by more than 3 |
| `evaluation/metriques` | toy cases whose IDF1 and number of changes are computed by hand |
| `schemas` | a file without the `X_m` column is refused with a clear message |

### 2. Integration tests (`tests/integration/`, less than a minute)

A small synthetic video is generated by the test: green pitch, colored rectangles that move and cross. The complete pipeline must find the tracks and the teams again. The detector is replaced by a fake detector that returns the known boxes: all the logic is tested without depending on a model.

### 3. Video non-regression tests (`tests/regression/`, to run before every commit that touches the pipeline)

- **Reference extracts**: the 5 30 s extracts of SoccerTrack v2 already processed (117093 at 0:00 and 2:00, 118575, 128057, 132877). More will be added, in particular a video filmed with a phone.
- **Versioned expected results**: `tests/regression/reference.json`, with for each extract the measures (recall, IDF1, identifier changes, players per team, referees) and a **tolerance**.
- **Rule**: a change is refused if a measure **degrades** beyond the tolerance on **a single** extract. If a measure **improves**, `reference.json` is updated in the same commit, explaining why in the commit message.
- **Two speeds**: the fast mode reuses the cached detections (a few seconds per extract); the full mode also reruns detection (about 2 minutes per extract), mandatory when the detector changes.
- The videos are not in git. A script downloads them and checks their SHA-256 hash, to be sure of testing on the same files.

## What does not change

The decisions of [CLAUDE.md](../CLAUDE.md) remain valid: deterministic vision pipeline (not an agent), no retraining on customers' videos, tactical camera first.
