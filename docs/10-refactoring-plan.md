# Refactoring plan: clean, tested and reliable code

Goal: move from the prototype scripts to the architecture of [08-code-architecture.md](08-code-architecture.md), **without losing the results already obtained**, then replace the dependencies forbidden in commercial use ([09-licenses.md](09-licenses.md)).

Rules during the whole refactoring:
- **The safety net first**: we freeze the current results as a reference before moving a single line of code.
- **One phase = one or several commits that pass all the tests.** We never mix "moving code" and "changing its behavior" in the same commit.
- Each phase has a **measurable end criterion**. As long as it is not reached, we do not move to the next one.

## Phase 0: environment and safety net ✅ (December 4, 2026)

| Step | Detail | End criterion |
|---|---|---|
| 0.1 | Download script: downloads the 4 reference videos, the annotations and the key points, with resume after an interruption and SHA-256 verification | A fresh clone finds exactly the same files |
| 0.2 | Freeze the current results of the 5 extracts in `tests/regression/reference.json`, with the code version (commit) | Versioned file |
| 0.3 | Cache the detection (`detections.parquet`) for the 5 extracts | The following steps rerun in a few seconds |

**End of phase 0**: one can answer in a few seconds the question "did my change degrade something?"

Done:
- Verified download (now [scorefoot/donnees.py](../src/scorefoot/donnees.py), `scorefoot telecharger`) and [tests/regression/donnees.json](../tests/regression/donnees.json): 9 files, verified hashes, public and gated download tested.
- Detection cache in the tracking step (`detections.parquet` + settings in `detections.json`, refused if the settings change, `--recalculer`, `--sans-video`). Verified on the 5 extracts: trajectories **identical to the byte** between the old code, the new code with YOLO and the new code from the cache.
- Non-regression (now [scorefoot/regression.py](../src/scorefoot/regression.py), `scorefoot regression`) and [tests/regression/reference.json](../tests/regression/reference.json): 8 measures checked per extract, with direction and tolerance. About 2 minutes for the 5 extracts from the cache, 10 to 12 minutes with `--complet`. Two successive runs give exactly the same figures.

## Phase 1: restructuring without behavior change ✅ (December 4, 2026)

| Step | Detail | End criterion |
|---|---|---|
| 1.1 | Move to **Python 3.12**, `pyproject.toml` with pinned dependencies | The reference results are identical in 3.12 |
| 1.2 | Create `src/scorefoot/` and move the code into modules (`geometrie`, `suivi`, `equipes`, `evaluation`, `io`) | Results identical to the reference, to the decimal |
| 1.3 | `configs/defaut.toml`: take all the thresholds out of the code | No magic number left (checked by reading) |
| 1.4 | `schemas.py`: verification of the data contracts between steps | A malformed file fails with a clear message |
| 1.5 | `manifest.json` at each run | Each output folder says with which code and which settings it was produced |
| 1.6 | Command-line interface: `scorefoot suivi`, `equipes`, `correction`, `pipeline`, `regression`, `telecharger` | The old scripts are deleted |
| 1.7 | `ruff`, typing, `logging` | `ruff check` without errors |

**End of phase 1**: same behavior, tidy code, `scorefoot regression` green.

Done:
- Python 3.12 (Homebrew) with exactly the same versions of numpy, pandas, scipy, opencv, supervision, torch and ultralytics. `SoccerNet` removed (unused). Separated dependencies: core (permissive licenses), `recherche` (Ultralytics AGPL, torch), `dev` (pytest, ruff, huggingface_hub).
- `src/scorefoot/` package (see the tree in [08-code-architecture.md](08-code-architecture.md)). The IoU computation of the evaluation moves from torchvision to numpy: the evaluation no longer depends on torch.
- [configs/defaut.toml](../configs/defaut.toml): 47 settings, with unit and justification (more were added later). An unknown or missing key makes the loading fail.
- Data contracts on `detections`, `trajectoires`, `equipes` and `trajectoires_corrigees`. `manifest.json` in each output folder.
- `scorefoot` command; the 6 old scripts and `requirements.txt` are deleted.
- `ruff check` and `ruff format` clean; `logging` instead of `print` in the steps.
- **Verification**: on the 5 extracts, detections, trajectories, teams, corrected trajectories and summaries **identical to the byte** between the old code (Python 3.9) and the new package (Python 3.12), detection included (`scorefoot regression --complet`). The fast non-regression goes from 2 to 1 minute (no more subprocesses).

## Phase 2: tests ✅ (December 4, 2026)

| Step | Detail | End criterion |
|---|---|---|
| 2.1 | Unit tests of each calculation module (list in [08-code-architecture.md](08-code-architecture.md)) | All calculation modules covered, tests in less than 30 s |
| 2.2 | Synthetic video and fake detector: integration test of the complete pipeline | The pipeline finds trajectories and teams on the synthetic video |
| 2.3 | Automatic non-regression test on the 5 extracts | `pytest -m regression` compares with `reference.json` with tolerances |

**End of phase 2**: every future change is verified by three levels of tests.

Done:
- **41 unit tests** (`tests/unitaires/`, less than a second) at the time: configuration, data contracts, cache, calibration, filters, IoU and matching, tracking measures (cases computed by hand: perfect tracking, identifier swap, extra person), jersey color, K-means, classification, switch point, cutting, re-linking, application and renumbering. The classification data reuses the colors measured on clip 117093. (118 tests today.)
- **5 integration tests** (`tests/integration/`, about 1 s): the test generates a synthetic video (22 players, 2 goalkeepers, referee, assistant referee), key points and annotations, then runs the three steps with a fake detector. It checks the tracking, the headcounts (10 + 1 per team), the correction (22 trajectories, no identifier change), the files produced, the `manifest.json` and the reuse of the cache.
- **Non-regression** in pytest (`pytest -m regression`, about 1 minute), cleanly skipped if the data is not there.
- **Sabotage control**: a setting is deliberately broken (variable `SCOREFOOT_CONFIG`) and we check that at least one test fails. The cutting margin, the deviation threshold, the track filter and the re-link gap are caught by the unit tests. The threshold of the first team sorting (`seuil_autre`) is only caught by the non-regression: on a clean synthetic scene, the refinement catches even an absurd threshold. The two levels complement each other.
- **Fragility found by the integration test**, recorded as an expected failure (`xfail`) and fixed in phase 4: when a team is very homogeneous, a player whose hue deviates by about 10 units was classified as a referee.
- No type checker (mypy) yet nor continuous integration on GitHub: to decide.

## Phase 3: replace the non-commercial dependencies ⚠️ (detector chosen, default switch pending)

| Step | Detail | End criterion |
|---|---|---|
| 3.1 | `Detecteur` interface; the Ultralytics implementation becomes a research option, not installed by default | The pipeline runs with any detector that respects the interface |
| 3.2 | **RF-DETR** detector (Medium or Large size, Apache 2.0), COCO weights, "person" class | On the 5 extracts: detection recall at least equal to YOLO11m − 1 point, time per image measured |
| 3.3 | If RF-DETR is insufficient: try D-FINE or DEIM | Same criterion |
| 3.4 | Replace the `supervision` ByteTrack (deprecated) by `trackers` (Apache 2.0); compare ByteTrack, OC-SORT and BoT-SORT | IDF1 at least equal to the reference on each extract |
| 3.5 | Update [09-licenses.md](09-licenses.md) | No ❌ dependency left in the product |

**End of phase 3**: the pipeline only uses permissive licenses, and the measures did not go backwards.

Progress as of December 5, 2026:
- 3.1 ✅ Detector choice in the configuration (`moteur`), one cache per detector (`detections_<model>.parquet`).
- 3.2 ⚠️ RF-DETR Medium integrated (1088 px tiles, float16, truncated boxes at inner edges removed): better in detection alone (98.8% against 97.6%), corrected IDF1 equivalent on average (0.867 against 0.870), but **criterion not reached on 118575** (recall after tracking −2.2 points) with the first tracker. Details in [07-test-video-analysis.md](07-test-video-analysis.md).
- 3.3 Not run (D-FINE, DEIM): D-FINE and RT-DETRv2 were compared on Kaggle on December 5 and discarded.
- 3.4 `trackers` 2.6.0 integrated (`suivi.tracker`), 13 unit tests, after a move to numpy 2 in two separate changes (scipy 1.13.1 → 1.16.3, then numpy 1.26.4 → 2.3.5), each verified by the tests and an identical non-regression. Comparison of 6 trackers × 2 detectors ([07-test-video-analysis.md](07-test-video-analysis.md)): **RF-DETR + C-BIoU** reaches the recall criterion on the 5 extracts and equals the reference in mean corrected IDF1 (0.871 against 0.870), with better headcounts, but regresses on identity in 117093 (11 lasting changes against 4).
- **Decision (December 5, 2026)**: the product will be **100% RF-DETR + C-BIoU** (Apache 2.0). The default switch happens **after phase 4**, once this pair reaches the reference on all the extracts. **Status on December 21, 2026: the switch has not been made.** The default configuration is still the YOLO11m reference with ByteTrack, and all the phase-4 measurements were made with it. The next step is to re-measure RF-DETR + C-BIoU with the phase-4 corrections on the 9 extracts, then switch the default.
- YOLO11x serves as an **internal quality-control tool** (a second opinion that flags disagreements, never a source of labels): rules in [12-yolo-quality-control.md](12-yolo-quality-control.md).
- Tool added: [scripts/video_validation.py](../scripts/video_validation.py), a control video that flags each identifier change (14 on 117093: 11 brief contacts of less than 0.25 s and 3 lasting changes of the same player).

## Phase 4: make tracking reliable (features S3 and S4)

All the figures of this phase were measured with the current default configuration (YOLO11m reference detections + ByteTrack).

| Step | Detail | End criterion |
|---|---|---|
| 4.1 ✅ | Understand the failures of the team classification on 118575 and 128057 (sheets, colors, positions) | Cause written in [07-test-video-analysis.md](07-test-video-analysis.md) (Dec 5, 2026) |
| 4.2 ✅ | Smoothing of the positions in meters and speed control | Done on Dec 5, 2026: smoothing (distance 154% → 101%), unit tests, no regression. Cut on measured speed discarded: swaps happen at 3.7 m/s ([07](07-test-video-analysis.md)) |
| 4.3 ✅ | Fix the classification (general method, not a per-extract setting) | Done on Dec 5, 2026: single central referee, goalkeepers on the pitch, color deviation per image; correct headcounts on 128057 (gap 11 → 0), mean IDF1 0.870 → 0.911 |
| 4.4 ✅ | Add validation extracts **never used for tuning** (118576, 128058) | Done on Dec 5, 2026: no degradation, variant chosen on these extracts (mean IDF1 0.846). Criterion IDF1 ≥ 0.90 not reached everywhere: what remains is the tracking (Re-ID) |
| 4.5 ❌ | Detect swaps between teammates by motion continuity (`scripts/diagnostic_identites.py`) | Attempt of Dec 6, 2026, **abandoned**: almost all identifier changes are brief flips at contact (overlapping boxes), few lasting swaps; mean IDF1 0.8539 → 0.8543, 128058:120 degraded. Code removed |
| 4.6 ✅ | Extra people: `hors_jeu` (out of play) role (long, motionless track stuck to a line) and central referee searched near the color of his assistants (`scripts/diagnostic_en_trop.py`) | Done on Dec 7, 2026 on 9 extracts: mean IDF1 0.8821 → 0.8871, extra people 0.38 → 0.20, no extract degraded, identical non-regression. Only one extract moves (118576:0: 0.749 → 0.793). **Limit**: on 132877:0 the referee has the color of team B (gap 3.0 < threshold 3.2), color alone does not separate him; 1 extra person remains. Rules tuned on one case: to confirm on new extracts |
| 4.7 ✅ | Feasibility of appearance Re-ID on 128058:120 (`scripts/essai_reid.py`: annotated crops of 42 px, ResNet18 **without pretrained weights**, test on a match never seen; find a player among his 11 teammates) | Dec 7, 2026. **Go** (criterion ≥ 60%). Chance 9%. General model (DINOv2-small) 35% and color histogram 38%: insufficient. Model trained on 117093 + 118575 + 132877: **76%** as a 10 s prototype, 54% on a single crop. 118575 alone: 58% / 41%. With 128057 added (probably the same match as 128058, same jerseys with sides swapped): 74% / 55%, no visible leak. Limits: annotated boxes (best case), 3 training matches; **track pieces of several seconds** must be compared, not single images. Nothing integrated into the pipeline |
| 4.8 ❌ | Appearance cut + re-link with an appearance cost on the **real tracks** of 128058:120 (`scripts/essai_reid_pistes.py`, model 4.7) | Dec 7, 2026, **no integration**: current IDF1 0.6952; appearance re-link alone 0.6858; cut + re-link 0.58 to 0.69 depending on the threshold. Detecting an identity change is good (AUC 0.93 on 2,287 windows) but the re-link does not follow: even with **perfect cuts** (pieces 97% pure) only 0.686 (appearance) or 0.704 (current re-link) is obtained; even a perfect re-link of the admissible links caps at 0.80. Cause: modest appearance discrimination between pieces (AUC 0.75, 60 true candidates against 188 false) and 20% of the true links refused by the safeguards (gap > 3 s, overlap, distance). Remaining lead: associate by appearance **during** tracking (BoT-SORT + Re-ID), not afterwards |
| 4.9 ✅ | Alignment of the annotated actions on our clips (`src/scorefoot/actions/alignement.py`) and criterion A (`scripts/critere_a.py`) | Dec 7, 2026. The 4-minute clips are extracts of halves: position found with the ball and the players (median gap 1.7 to 2.5 m against at least 3.3 m for the next one, no axis flip, 6 matches out of 6). 128057 and 128058 are two windows of the same half (offsets 3 and 5,944). Link annotated player ↔ track by vote and one-to-one assignment, team constraint: agreement 59 to 70% of the actions, known limit (the annotated ball is about 2 m from the actor). Criterion A: **79.2%** (83.2% at ±0.5 s) on 125 actions: just under 80%; the measure mostly reflects identity continuity, little sensitive to the errors of the link |
| 4.10 ✅ | Readable clips: cropped view that follows the player (center smoothed 1 s, feet at 60% of the height), ellipse and number (`clips/rendu.py`), track gaps filled | Dec 7, 2026, visual check on 117093: player at the center, circled, context visible (1280 × 720). 6 tests |
| 4.11 | Feasibility of the ball (S5): generic RF-DETR COCO "sports ball" on tiles at the action images of 117093 (`scripts/essai_ballon.py`) | Dec 7, 2026. 100 actions (excluding out-of-play). Confidence ≥ 0.2: 27% within 3 m, 50% within 6 m, 0.9 to 1.2 false detections per image; ≥ 0.05: 40% / 72% but 21 false detections per image. Ball of 10 px. **Not enough in detection alone**; the recall of low-threshold candidates (72% at 6 m) leaves room for temporal tracking (continuous ball, bounded speed). The annotated position is only accurate to about 2 m, which limits the measure |
| 4.12 ❌ | Temporal tracking of the ball (dynamic programming over candidates, `src/scorefoot/ballon/trajectoire.py`, 5 tests) measured on 117093, 2 minutes, 42 actions (`scripts/essai_ballon_suivi.py`) | Dec 7, 2026. **No improvement**: within 3 m, 13% (0–60 s) and 22% (60–120 s), identical to the best candidate alone; within 6 m, 26% and 48%. The path covers 100% of the images: with about 20 candidates per image, chains of false detections always respect the maximum speed. The settings (bias, break, speed) change almost nothing. The right candidate is often present (72% at 6 m) but badly ranked: a **fine-tuned ball detector** is needed (phase 5), not more logic afterwards |
| 4.13 ❌ | Fine-tuned ball detector: RF-DETR Medium on TeamTrack (football, fixed fisheye camera), 10 epochs, 640 px tiles, T4 GPU, 35 min, 1,189 training balls (`src/scorefoot/ballon/entrainement.py`, campaign step `ballon`, `scripts/essai_ballon_modele.py`) | Dec 9-21, 2026, measure on 117093 (100 actions, another camera): confidence ≥ 0.2: 30% within 3 m, 50% within 6 m, 1.4 false detections per image (generic: 27% / 50% / 1.2). At low threshold (≥ 0.05): 35% / 63% with 5.5 false detections per image against 40% / 72% with 22. **Fewer false detections, no more recall.** Probable causes: few clips (about 10), domain change, labels estimated when the ball is hidden, validation done on a clip also present in the training (optimistic: F1 0.75 / recall 0.62). Leads: background subtraction (fixed camera), multi-frame model of the TrackNet type, more data |

**End of phase 4**: version 1 criteria on the tracking reached (correct teams and IDF1 ≥ 0.90 everywhere). Status: reached on 6 of 9 extracts; the 3 densest extracts (118575, 118576:0, 128058:120) stay at 0.70 to 0.79, accepted as a limit of version 1.

## Phase 5: train our own detector

Fine-tune RF-DETR on SoccerTrack v2 (CC BY 4.0) with **4 classes**: player, goalkeeper, referee, ball.

- **Labels: the human annotations of SoccerTrack v2**, not the predictions of YOLO. They are better (YOLO sees about twenty extra people per image and misses the ball) and they avoid any license risk: Ultralytics considers that any model "derived" from YOLO falls under the AGPL, and training a model on its predictions (distillation) is a legal gray area.
- **To check before starting**: that `gsr/` really contains boxes for goalkeepers and referees (the boxes of `boxes.parquet` only cover the 22 players). For the **ball**, the SoccerTrack trajectory is interpolated between the actions: it is not enough as an image-by-image label. Annotated ball images from elsewhere will be needed (CC BY 4.0 datasets such as TeamTrack, tried in 4.13, or our own annotations).
- **YOLO11 is only a reference to beat**, locally, for research. Never as a source of labels.
- **Split by match**, never by image: training on 117092, 118576, 118577, 118578, 128058, 132831; the 4 matches of the non-regression tests (117093, 118575, 128057, 132877) are never seen at training.
- **Automated experiment loop (possible)**: an agent changes a setting, trains, evaluates on the validation matches and keeps what improves. Safeguards: a final test set never shown to the loop, a time and compute budget fixed in advance, each attempt noted (settings, results, commit).
- Compute: a fine-tuning on the Mac is possible but slow; a cloud GPU rented by the hour is more realistic. Comparison of offers: [11-gpu-cloud.md](11-gpu-cloud.md) (recommendation: test on Kaggle, train on RunPod).

## Afterwards

The features of [00-version-1.md](00-version-1.md), in the planned order (minimap, block, physical data, ball, possession, clips...). Each new feature arrives with its unit tests and its measures in `reference.json`.

## Risks and countermeasures

| Risk | Countermeasure |
|---|---|
| RF-DETR worse than YOLO11 on the small far-side players | Tiles (`sahi`, MIT); fine-tuning (phase 5); D-FINE or DEIM |
| Overfitting of the thresholds on the reference extracts | Separate validation extracts, never used for tuning (step 4.4) |
| Different results between Python 3.9 and 3.12, or between library versions | Phase 1.1 verifies equality before any other change; pinned versions |
| Slow Mac for detection | Detection cache; cloud GPU later |
| Test dataset too homogeneous (a single stadium, stitched panoramic camera) | Add a video filmed with a phone as soon as possible |

## Opinion on advice received from another agent (December 4, 2026)

| Advice | Opinion |
|---|---|
| Do not shrink the image to 640 px; tiles with SAHI | ✅ Right. Already done: detection at full resolution (4096 px). Tiles brought nothing for the players (tested), but SAHI (MIT) is to try for the **ball** |
| Fine-tune YOLO11 with 4 classes (player, goalkeeper, referee, ball) | ✅ Good idea for the 4 classes, ❌ **but not with YOLO11: AGPL-3.0**, incompatible with a closed commercial product. Same idea with RF-DETR (phase 5) |
| Tracker with Re-ID: BoxMOT, StrongSORT, OSNet | ⚠️ **BoxMOT is AGPL-3.0**: to avoid. Use `trackers` (Apache 2.0) and a Re-ID of our own or `torchreid` (MIT, weights to check) |
| K-means on jersey color to forbid swaps between teams | ✅ Already done (`equipes.py`, `correction_suivi.py`), made reliable in phase 4 |
| Pitch mask before tracking | ✅ Already done (filter at 6 m from the lines, then the track filter) |
| Kalman tuned on human speed | ✅ Useful. ByteTrack already contains a Kalman in pixels; we add a speed control in meters (step 4.2) |
| A single homography for the whole match | ⚠️ True for a simple camera. **False for SoccerTrack**, whose panorama is stitched from several cameras: a single homography does not fit, hence the current "thin plate" spline |
