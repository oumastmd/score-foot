# Version 1: features

This file fixes **what we build in version 1** and what we leave for later. Every new task must match a line of this file; otherwise, we add it here first.

## Goal of version 1

A **local tool** (Python scripts on a Mac) that takes the video of a match filmed with a **fixed tactical camera** and produces two things from the same player tracking:

1. **Per-player clips**: a montage of all the ball actions of each player.
2. **Tactical analysis**: a top-down view of the match, the structure of each team and a match report.

No website, no account, no payment: version 1 is meant to prove that the pipeline works on real matches.

## Common base

| # | Feature | Output | Status |
|---|---|---|---|
| S1 | Pitch calibration (pixels → meters) | pixel ↔ meter conversion | ⚠️ With the key points supplied by the dataset. To do: points clicked by the user |
| S2 | Player detection and tracking | `trajectoires.parquet`, annotated video | ⚠️ [etapes/suivi.py](../src/scorefoot/etapes/suivi.py). The target product pipeline is RF-DETR (Apache 2.0) + C-BIoU, equivalent to the reference before phase 4 (corrected IDF1 0.871 against 0.870); **the default configuration and all phase-4 measurements still use the YOLO11m reference (AGPL, not allowed in the product) with ByteTrack**. Re-measuring RF-DETR + C-BIoU with the phase-4 corrections is the step before switching the default: see [07-test-video-analysis.md](07-test-video-analysis.md) |
| S3 | Teams, goalkeepers and referees from jersey color | `equipes.parquet` | ✅ [equipes/classement.py](../src/scorefoot/equipes/classement.py): correct headcounts on the tuning extracts, validated on extracts never used for tuning (phases 4.3 to 4.6) |
| S4 | Tracking correction from color (cut at swaps, re-link), smoothed positions and speeds | `trajectoires_corrigees.parquet` | ✅ [suivi/correction.py](../src/scorefoot/suivi/correction.py), [lissage.py](../src/scorefoot/suivi/lissage.py): mean IDF1 0.887 on 9 extracts |
| S5 | Ball detection and tracking | ball trajectory in meters | ⚠️ Attempt of Dec 7, 2026 (`scripts/essai_ballon.py`): RF-DETR without retraining (COCO class "sports ball", 1088 px tiles) finds the ball within 3 m of its annotated position in 27% of the actions of 117093 with about 1 false detection per image (confidence ≥ 0.2), 40% with 22 false detections per image (≥ 0.05): **insufficient alone** (target 80%). Ball 10 px tall. Temporal tracking of the candidates tried: no gain (13 to 22% at 3 m, 4.12). Detector fine-tuned on TeamTrack (4.13, Dec 21): same 27 to 30% at 3 m, but 4 times fewer false detections at low threshold. **The ball remains the hard part**: next leads, background subtraction (fixed camera) and a multi-frame model (TrackNet), more data |
| S6 | Possession: who has the ball, image by image | possession sequences | ❌ To do |
| S7 | One-command run on a video | complete output folder | ✅ `scorefoot pipeline` chains S2 to S4; `scorefoot regression` on the reference extracts |

## Module A: per-player clips

| # | Feature | Output | Status |
|---|---|---|---|
| A1 | Cutting the actions: from 2 to 3 s before the reception to the pass, the shot or the loss, plus 2 to 3 s | list of actions (player, start, end, type) | ⚠️ Windows and merging done ([clips/montage.py](../src/scorefoot/clips/montage.py), 2.5 s before and after) from a list of actions; **temporary source** = annotated actions of SoccerTrack v2. Detected actions depend on S5 and S6 |
| A2 | Montage of one video per player (ffmpeg) | one `.mp4` per player identifier | ✅ `scorefoot clips` ([clips/produire.py](../src/scorefoot/clips/produire.py), [rendu.py](../src/scorefoot/clips/rendu.py)): three modes (`panorama`, `surligne`, `recadre` by default, a 960 × 540 px view following the player, ellipse and number); 16 actions → 10 montages on 117093. **Remaining**: the actions come from the annotations (S5 and S6 missing) |
| A3 | Simple manual correction: merge two identifiers that are the same player, give a name | mapping file | ✅ [clips/correspondance.py](../src/scorefoot/clips/correspondance.py): JSON `{"fusions": [[3, 17]], "noms": {"3": "Ali"}}`, tested |

## Module B: tactical analysis

| # | Feature | Output | Status |
|---|---|---|---|
| B1 | Minimap: top-down view of the pitch with the players and the ball, synchronized with the video | video or overlay | ❌ To do (possible right now without the ball) |
| B2 | Actual formation of each team, with and without the ball (4-4-2, 4-3-3...) | formation per phase | ❌ To do |
| B3 | Block: height, width, compactness, distance between lines | curves over time | ❌ To do (possible right now) |
| B4 | Pressing: number of players around the carrier, reaction time after a loss | indicators per sequence | ❌ To do (depends on S6) |
| B5 | Physical data per player: distance, top speed, sprints, heatmap | table and images | ❌ To do (possible right now) |
| B6 | One-page match report (HTML or PDF) that groups B2 to B5 | `rapport.html` | ❌ To do |

## Success criteria of version 1

Measured on the SoccerTrack v2 validation extracts (see [07-test-video-analysis.md](07-test-video-analysis.md)):

- teams, goalkeepers and referees correct on **all** validation extracts;
- corrected tracking IDF1 of at least **0.90** on every extract (reached on 6 of 9 extracts on Dec 7, 2026; the 3 densest are at 0.70 to 0.79);
- ball located on at least **80%** of the images where it is in play;
- clips: at least **80%** of the actions of the `bas/` annotations found with the right player (measure: `scripts/critere_a.py`, **79.2% on Dec 7, 2026** on 9 extracts, 83.2% at ±0.5 s; failures on 118575, 118576:0 and 128058:120, the same extracts as the low IDF1);
- a full 45-minute match processed without intervention, in less than 3 hours on the Mac.

## Work order

0. **Code refactoring** according to [10-refactoring-plan.md](10-refactoring-plan.md): non-regression safety net, clean package, tests, replacement of Ultralytics (AGPL) by an Apache 2.0 detector.
1. **Make S3 reliable** on the 5 validation extracts (phase 4 of the refactoring: it is the base of everything else). ✅
2. B1, B3 and B5, which do not need the ball.
3. S5 then S6 (ball and possession).
4. A1, A2 and A3 (clips).
5. B2, B4 and B6 (formation, pressing, report).
6. S1 without supplied key points, then a test on a video filmed with a phone.

## Validation status (December 21, 2026)

Chain S2 → S4 on 30 s per extract. Corrected IDF1 (YOLO11m reference detections + ByteTrack + color correction, the current default configuration):

| Extract | Corrected IDF1 | | Extract | Corrected IDF1 |
|---|---|---|---|---|
| 117093, 0:00 | 0.992 | | 118576, 0:00 *(validation)* | 0.793 |
| 118576, 2:00 *(validation)* | 0.968 | | 118575, 0:00 | 0.785 |
| 128058, 0:00 *(validation)* | 0.972 | | 128058, 2:00 *(validation)* | 0.695 |
| 128057, 0:00 | 0.955 | | 117093, 2:00 | 0.869 |
| 132877, 0:00 | 0.955 | | **Mean of the 9** | **0.887** |

History: on December 4, 2026, before the phase-4 corrections, players were classified as referees and removed on 118575 and 128057, and the correction degraded the tracking on 128057 (IDF1 0.88 → 0.78). The corrections are described in [14-research-and-results.md](14-research-and-results.md).

## Outside version 1 (later)

- **SaaS version**: upload, task queue, automatic deletion, terms of service, GDPR and local data-protection rules. See [later/legal.md](later/legal.md) and [later/costs.md](later/costs.md).
- **LLM verification cascade** (Claude Haiku 5.5 then Opus 5.5) on doubtful clips.
- **Jersey-number OCR and Re-ID** to recognize a player over a whole match.
- **TV video** (shot changes, replays, zooms).
- Detection of fine events (pass types, duels) and value models (xG, xT).
- Tactical commentary written by an LLM in French, Arabic or Moroccan Arabic.
