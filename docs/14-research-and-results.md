# Research and results: what we tried, measured and chose

This document tells the story of the project: every question asked, every test run, every figure measured, and **why** each method was kept or discarded. It complements the technical files ([07](07-test-video-analysis.md) for detailed measurements, [10](10-refactoring-plan.md) for the phased plan, [09](09-licenses.md) for licenses). Last updated: December 21, 2026.

> **Summary.** score-foot turns a fixed tactical-camera football video into per-player clips and tactical analysis. This repository is a research prototype. The detection / tracking / team-classification pipeline reaches a mean IDF1 of 0.887 over 9 30-second extracts (5 used for tuning, 4 held out). **Important: that figure was measured with the YOLO11m reference detector (AGPL, research only) and ByteTrack, the current default configuration.** The product pipeline, which uses only permissive licenses (RF-DETR + C-BIoU, Apache 2.0), was equivalent before the phase-4 corrections (0.871 against 0.870); re-measuring it with the corrections is the step before switching the default. Several ideas were tested and **rejected with measurements** (motion-based swap detection, appearance Re-ID, temporal ball tracking); the ball remains the main open problem. Every number below can be reproduced from the code and the test data (see "Reproduce").

## Contents

1. [The problem and the chosen method](#1-the-problem-and-the-chosen-method)
2. [Data and how we measure](#2-data-and-how-we-measure)
3. [Choice of the detector](#3-choice-of-the-detector)
4. [Choice of the tracker](#4-choice-of-the-tracker)
5. [Teams, goalkeepers, referees](#5-teams-goalkeepers-referees)
6. [Smoothed positions and speeds](#6-smoothed-positions-and-speeds)
7. [Discarded attempts on player identity](#7-discarded-attempts-on-player-identity)
8. [Module A: per-player clips](#8-module-a-per-player-clips)
9. [The ball: the hard part](#9-the-ball-the-hard-part)
10. [Running on Kaggle: what worked and why](#10-running-on-kaggle-what-worked-and-why)
11. [Licenses and working rules](#11-licenses-and-working-rules)
12. [Current limits and next steps](#12-current-limits-and-next-steps)
13. [Reproduce](#13-reproduce)

---

## 1. The problem and the chosen method

**Goal.** From the video of a match filmed by a fixed tactical camera (the whole pitch in the image), produce, on the same player tracking: (A) one clip per player for each of their actions with the ball, (B) a tactical analysis (minimap, block, physical data, report).

**Chosen method: a deterministic computer-vision pipeline**, not a language agent that "decides":

```
4096×1080 video → person detection (RF-DETR, full-resolution tiles)
                → tracking (C-BIoU / OC-SORT) → positions on the pitch (calibration in meters)
                → teams / goalkeepers / referees (jersey color)
                → tracking correction (cut at identifier swaps, re-link)
                → smoothed positions, speeds → clips (module A) / analysis (module B)
```

**Why this method rather than another?**
- **Measurable.** Each step is measured against human annotations (recall, IDF1). A language agent would give neither reproducible figures nor a license guarantee.
- **No hidden dependency.** Each model and library is chosen for its license (see §11): the goal is a possible commercial product, not only a demonstration.
- **Everything is configurable and traced.** All thresholds are in [`configs/defaut.toml`](../configs/defaut.toml) with their unit and the measurement that justifies them; every run writes a `manifest.json` (commit, settings, versions, hashes).

## 2. Data and how we measure

- **Data: SoccerTrack v2** (university matches, fixed panoramic camera, 4096×1080 at 25 fps, CC BY 4.0 license). The videos and annotations are **not** in this repository (see [`CREDITS.md`](../CREDITS.md)).
- **Extracts**: 30 seconds each. 5 extracts are used for **tuning** (117093 at 0:00 and 2:00, 118575, 128057, 132877); 4 others (118576 and 128058, at 0:00 and 2:00) are used for **validation**: they were never used to tune a threshold. This is the project's anti-overfitting rule.
- **Measures**: detection recall (IoU ≥ 0.5), **IDF1** (quality of player identity over the whole duration), IDR, number of identifier changes, extra people per image, headcounts per team (a typical image should show 10 field players + 1 goalkeeper per team and 1 central referee).
- **Check**: IDF1 is recomputed in the standard sense (global assignment, TrackEval); the gap with our measure is 0.001 to 0.006, so the figures are reliable.
- **Non-regression**: every change passes 118 tests (unit and integration, about 2 s) and a video comparison on the reference extracts (about 1 min). A measure that degrades on a single extract blocks the commit.

## 3. Choice of the detector

**Question**: which person detector, under a permissive license, finds the tiny players (about 40 px tall) at the far side of the pitch?

Starting point: **YOLO11 (Ultralytics) is under AGPL-3.0**, incompatible with a closed commercial product. It is only used as an internal control tool ([`docs/12`](12-yolo-quality-control.md)): none of its outputs is copied into data or models.

Detector bench (50 images, 10 per extract; Tesla T4 GPU on Kaggle):

| Detector (1088 px tiles) | License | Recall | s / image |
|---|---|---|---|
| **RF-DETR Medium, float16** | Apache 2.0 | **0.991** | **0.26** |
| RF-DETR Large | Apache 2.0 | 0.989 | 0.25 |
| D-FINE X | Apache 2.0 | 0.984 | 1.76 |
| D-FINE L | Apache 2.0 | 0.981 | 1.02 |
| RT-DETRv2 R50 | Apache 2.0 | 0.953 | 1.26 |
| YOLO11m (reference, AGPL) | AGPL | 0.976 | 0.37 |

**Decision: RF-DETR Medium, on 1088 px tiles, float16.**
- **Tiles are essential.** On a downscaled whole image, RF-DETR loses the far-side players (69 to 72% recall versus 98.8% on tiles).
- The Large model brings nothing over Medium; D-FINE is 4 to 7 times slower and worse; RT-DETRv2 is clearly worse.
- **Pitfall met and fixed**: a player cut by a tile edge was detected twice (truncated box + whole box); we remove the truncated boxes at the inner edges of tiles.

## 4. Choice of the tracker

6 trackers (`trackers` library, Apache 2.0) × 2 detectors × 5 extracts, on identical detections (cache).

| Detector / tracker | Corrected IDF1 | ID changes | Headcount gap |
|---|---|---|---|
| YOLO11m / OC-SORT | 0.873 | 22.2 | 4.0 |
| RF-DETR / OC-SORT | 0.866 | 32.2 | 2.8 |
| **RF-DETR / C-BIoU** | **0.871** | 26.0 | **2.8** |
| RF-DETR / ByteTrack | 0.867 | 31.0 | 3.2 |
| RF-DETR / BoT-SORT (no camera compensation) | 0.854 | 25.8 | 4.0 |
| RF-DETR / SORT | 0.822 | 37.8 | 2.6 |

**Decision: RF-DETR + C-BIoU** (OC-SORT equivalent) for the product. **No tracker dominates** on all extracts; the order changes from one extract to another. So we do not look for a magic tracker: identity is corrected afterwards using color (§5).

Two pitfalls avoided: the library also returns untracked detections (identifier -1), and its default "sure detection" threshold (0.6) discards players detected with lower confidence; we align it to 0.25.

## 5. Teams, goalkeepers, referees

*All figures in this section were measured on the current default configuration (YOLO11m detections + ByteTrack); the corrections themselves do not depend on the detector, but they have not yet been re-measured on RF-DETR + C-BIoU.*

**Method**: the color of the upper part of the jersey (box area, grass removed) of each track, classified into two teams (weighted K-means, then per-team typical deviations), then: goalkeeper (the special case closest to each goal), assistant referees (along a touchline), a single central referee.

**Why color?** It is the simplest and most robust signal of a garment, and it freely provides what is needed to **detect identifier swaps between opponents**: a player whose color changes team for more than one second has changed track. We cut there and re-link the pieces.

**Failures diagnosed (December 4 and 5)**: on 118575 and 128057, real players were taken for referees (sun and shade change the brightness of white), then removed; the correction then degraded the tracking.

**Corrections, validated on extracts never seen**:
1. a **single central referee** at a time (a football constraint), plus the pieces of the same color that do not overlap in time;
2. goalkeepers and attached pieces **only on the pitch** (the substitute sitting near the goal is no longer a goalkeeper);
3. typical color deviation measured **over all frames** of the team's players (not on track medians), which tolerates shade;
4. **"out of play" role**: track of at least 10 s, motionless and stuck to a line (substitute, staff);
5. the central referee is searched **near the color of the assistants** (same kit).

| Step | Mean IDF1 |
|---|---|
| Before phase 4 (5 tuning extracts) | 0.870 |
| After corrected classification (4.3), same 5 extracts | **0.911** (128057: 0.779 → 0.955) |
| Variants on 4 extracts never seen | old 0.839; chosen **0.846** |
| 9 extracts, before / after 4.6 (out of play, referee) | 0.8821 → **0.8871** (extra people 0.38 → 0.20) |

Final result per extract: 117093 (0:00) 0.992 · 118576 (2:00) 0.968 · 128058 (0:00) 0.972 · 128057 0.955 · 132877 0.955 · 117093 (2:00) 0.869 · 118576 (0:00) 0.793 · 118575 0.785 · 128058 (2:00) 0.695.

**Known limit**: on 132877, the referee wears the color of team B (gap 3.0 for a threshold of 3.2): color alone does not separate him.

## 6. Smoothed positions and speeds

The ground point of a box jitters from one image to the next (the box changes size when a player is hidden; 1 px is worth about 0.5 m at the far side of the pitch). Without smoothing, the **distance covered is overestimated by half (154% of the annotations)**.

**Choice**: sliding median (removes isolated jumps) then sliding mean (removes jitter) over 5 images, with symmetric extension at the edges and a cut at gaps. **Distance brought back to 101%**, position error unchanged; speed measured over 0.5 s.

**Discarded**: a cut on impossible speed to detect identifier swaps. Measured: swaps happen at a median speed of 3.7 m/s (indistinguishable from normal running), while raw noise reaches 25 m/s within one image.

## 7. Discarded attempts on player identity

IDF1 stays low (0.70 to 0.79) on three extracts with grouped play. Three ideas were tested, **each measured, each rejected**:

**7.1 Detect swaps between teammates by motion continuity (4.5).** Idea: if two teammates cross, check whether swapping their identities makes the trajectories smoother. Result: mean IDF1 0.8539 → 0.8543, one extract degraded. **Why**: almost all "identity changes" are brief flips at contact (overlapping boxes), not lasting swaps; of 34 contacts in one extract, none was judged a swap. Code removed.

**7.2 Appearance Re-ID: feasibility (4.7).** Question: does an appearance model separate two teammates at about 42 px tall? Protocol: find a player among his 11 teammates (chance: 9%), on a match never seen.

| Model | Rank 1 (10 s prototype) |
|---|---|
| Color histogram | 38% |
| DINOv2-small, no training | 35% |
| **ResNet18 without pretrained weights, trained on 3 other matches** | **76%** (54% on a single crop) |
| same, 118575 alone | 58% |

A general-purpose model is not enough, a model **trained on football** is (criterion ≥ 60% reached). Check: 128057 and 128058 are two windows of the same match (same jerseys, sides swapped); adding it to the training changes nothing (74%).

**7.3 Re-ID on real tracks: cut and re-link (4.8).** On the worst extract (128058, 2:00):

| Variant | IDF1 |
|---|---|
| Current correction (color + motion) | 0.6952 |
| Appearance re-link alone | 0.6858 |
| Appearance cut + re-link (4 thresholds) | 0.648 to 0.688 |
| **Perfect cuts** (oracle) + appearance re-link | 0.686 |
| Perfect re-link of admissible links | 0.800 |

**Why it does not work**: detecting an identity change is good (AUC 0.93), but the re-linking does not follow, even with perfect cuts. Appearance separates the candidate pieces poorly (AUC 0.75: 60 true candidates against 188 false ones, all close teammates) and 20% of the true links are refused by the safeguards (gap > 3 s, overlap, distance). The ceiling of a post-processing step is 0.80 on this extract. **Decision: we accept this limit for version 1** (mean IDF1 0.887); the remaining, heavier option is to associate by appearance during tracking.

## 8. Module A: per-player clips

- **Alignment of the action annotations** (SoccerTrack v2 `bas/`) on our 4-minute clips: actions are numbered in the video of a half; the position of the clip is found with the ball and the players. Median gap of 1.7 to 2.5 m for the right offset, against at least 3.3 m for the next one, on the 6 matches (no axis flip).
- **A2**: one ffmpeg montage per player (2.5 s windows before and after each action, merged for the same player). Three modes: `panorama` (raw cut), `surligne` (highlighted), `recadre` (cropped: a 960×540 px view that follows the player, with an ellipse and a number). **Why cropping**: in a 4096 px panorama, the 22 players are tiny and nothing says which one is concerned.
- **A3**: a JSON file to merge identifiers and name the players.
- **Criterion A (≥ 80% of actions with the right player)**: **79.2%** on 125 actions (83.2% at ±0.5 s), with the annotated actions as a temporary source (the product does not yet have its own ball). Failures fall on 118575, 118576 (0:00) and 128058 (2:00), the same extracts as the low IDF1.

## 9. The ball: the hard part

Without a detected ball, there is no possession or actions: module A therefore uses the annotations for now. The ball is **about 10 px tall** in the panorama.

| Attempt | Result (117093, 100 actions) |
|---|---|
| **Generic RF-DETR** (COCO class "sports ball", tiles) | within 3 m: 27% (about 1 false detection per image); 40% with 22 false detections per image |
| **Temporal tracking** (dynamic programming over candidates, maximum speed) | **no gain**: 13 to 22% at 3 m, same as the best candidate alone |
| **RF-DETR fine-tuned on TeamTrack** (football, fixed fisheye camera, 10 epochs on a T4 GPU, 35 min) | 30% at 3 m and 50% at 6 m (confidence ≥ 0.2, 1.4 false detections per image); at low threshold, 35% / 63% with **5.5** false detections per image instead of 22 |

**What this shows.**
- Temporal tracking is useless as long as there are about 20 candidates per image: chains of false detections always respect the maximum speed. The right ball is often among the candidates (72% at 6 m) but badly ranked.
- Fine-tuning **reduces false detections** but **does not raise recall** above the generic model. Probable reasons: few training clips (1,189 balls), a **domain change** (8K fisheye from another stadium versus our panorama), labels estimated when the ball is hidden, and a validation done on a clip that is also in the training set (hence too optimistic: F1 0.75 and recall 0.62 in internal validation, against 30% real at 3 m on our actions).
- **Caution on the measure**: the annotated position of the ball is only accurate to about 2 m; one cannot measure finely below 3 m.

**Leads**, in order: background subtraction (the camera is fixed: keep only what moves, which removes spare balls, cones and stains), a multi-frame model of the TrackNet type (license to check), more training clips and annotated ball images on our own camera.

## 10. Running on Kaggle: what worked and why

Heavy processing (detector comparison, training) runs on a Kaggle GPU (Tesla T4), with the **same code** as on the Mac.

**Chosen method: the Mac sends the code into a private dataset (`git archive` of the pushed commit, plus `SOURCE.json`: repository, commit, clean tree); the notebook copies it, installs the same versions and writes light results.** Launched with the `kaggle` command-line tool.

**Why not something simpler?** Three dead ends found on December 5:
- a notebook launched by `kaggle kernels push` **cannot read Kaggle secrets** (so no private GitHub clone);
- a notebook launched by the Kaggle MCP server reads the secrets but **its input data is not attached**;
- Kaggle **flattens** the content of a single-folder dataset: the notebook therefore looks for the code wherever it is.

Consequence: **no secret and no GitHub clone on Kaggle**, and the exact commit is traced.

**Limits experienced**: T4 queue from a few minutes to more than 10 hours; at most 2 GPU sessions; Kaggle provides Python 3.13 (our tests pass); CUDA computation gives slightly different measures from the Mac's MPS computation (6 measures out of tolerance on the same reference), so **the non-regression reference is only valid on the Mac**.

## 11. Licenses and working rules

- **No AGPL, code-linked GPL, "non-commercial" or "research only" dependency in the product.** Every library, model or dataset is first recorded in [`docs/09`](09-licenses.md), with a **log of the resources actually used** (proof of provenance).
- **YOLO**: quality control only, never a source of labels or models ([`docs/12`](12-yolo-quality-control.md)).
- **SoccerNet** excluded from the product (research NDA); **RF-DETR XL and 2XL sizes** excluded (other license).
- **Re-ID**: OSNet model-zoo weights discarded (trained on datasets with research terms); we trained a ResNet18 **without pretrained weights** on CC BY 4.0 data.
- **Test data**: CC BY 4.0, cited in [`CREDITS.md`](../CREDITS.md). No customer video on a non-European third-party service.
- **No overfitting**: a threshold is tuned on the reference extracts and validated on extracts never used.

## 12. Current limits and next steps

| Topic | Status |
|---|---|
| Teams and tracking | Mean IDF1 0.887 (YOLO11m reference + ByteTrack); **0.70 to 0.79 on the three densest extracts**; RF-DETR + C-BIoU to be re-measured with the phase-4 corrections |
| Ball, possession, actions | **Unsolved**: the product does not yet have its own actions |
| Module B (minimap, block, physical data, report) | To do; possible without the ball |
| Calibration | Key points supplied by the dataset; automatic calibration to do |
| Other camera (phone, TV) | Not tested |

Planned next: background subtraction and a multi-frame model for the ball; module B (minimap, block, physical data) in parallel; then possession and detected actions.

## 13. Reproduce

```bash
git clone https://github.com/oumastmd/score-foot.git && cd score-foot
python3.12 -m venv .venv && .venv/bin/pip install -e ".[detection,recherche,dev]"
.venv/bin/hf auth login && .venv/bin/scorefoot telecharger     # test data (gated access, terms to accept)
.venv/bin/pytest && .venv/bin/pytest -m regression              # 118 tests + video non-regression
.venv/bin/scorefoot campagne --ou local --rapide                # check in a few minutes
```

Research scripts (outside the package, one per experiment): [`scripts/`](../scripts/) — `comparer_detecteurs.py`, `comparer_trackers.py`, `valider_variantes.py`, `diagnostic_*.py`, `essai_reid*.py`, `essai_ballon*.py`, `critere_a.py`. Command names, configuration keys and file names in the code are French (the project started in French).
