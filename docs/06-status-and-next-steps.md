# Project status and next steps

Last updated: December 21, 2026.

## Done

- [x] Feasibility study: idea, architecture, costs, competition, legal (see the other files in `docs/`).
- [x] Project folder created.
- [x] Python environment `.venv/` (now Python 3.12) with `huggingface_hub` and the vision dependencies.
- [x] Hugging Face account created by the user, and Hugging Face MCP server declared in `.mcp.json`.
- [x] **First test video downloaded**: clip `117093` of SoccerTrack v2, in `data/raw/soccertrack_v2/` (see [05-data-resources.md](05-data-resources.md)).
  - `videos/117093.mp4`: 291 MB, 4 minutes (5,976 images at 25 fps), 4096×1080, fixed panoramic camera over the whole pitch.
  - `annotations/boxes.parquet`: reference boxes (22 players on each image, tracking identifiers) for the clips. Used to measure the accuracy.
  - `sequences.parquet`: fps, number of images and resolution of each clip.
- [x] **Files of the official repository** `atomscott/soccertrack-v2` for the 6 matches used, in `data/raw/soccertrack_v2_officiel/`: ball actions (`bas/`), ball trajectory (`ball/`), reference tracking (`mot/`), pitch calibration (`raw/`).
- [x] Vision dependencies installed ([pyproject.toml](../pyproject.toml)), ffmpeg through `imageio-ffmpeg`.
- [x] Video analysis, YOLO test and tracking prototype on 30 s: see [07-test-video-analysis.md](07-test-video-analysis.md).
- [x] Code and documentation versioned with git and published on GitHub (branch `main`, public since December 21, 2026). Videos, model weights and `.venv` are not versioned.
- [x] Refactoring phases 0 to 4 ([10-refactoring-plan.md](10-refactoring-plan.md)), module A (clips), and the research attempts on identity and on the ball: see [14-research-and-results.md](14-research-and-results.md).

## Waiting for the user

Claude cannot do these steps in the user's place:

- [ ] **Accept the SoccerNet NDA** on the Hugging Face dataset page (link from [soccer-net.org/data](https://www.soccer-net.org/data)). Only needed for research on TV video; SoccerNet is never used in the product.
- [x] Hugging Face command-line login (`hf auth login`) done by the user.
- [x] Access to the official repository `atomscott/soccertrack-v2` accepted by the user.
- [ ] **Choose a license** for the code (none is granted for now: all rights reserved).

## Next technical steps

The version 1 features, their status and the work order are in [00-version-1.md](00-version-1.md). The list below keeps the history of the steps.

1. [x] Install ffmpeg and the vision dependencies: `imageio-ffmpeg` (ffmpeg 7.1), `ultralytics`, `supervision`, `torch` with MPS, `opencv-python`, `pandas` and `pyarrow`. Versions in [pyproject.toml](../pyproject.toml).
2. [x] Download a first video into `data/raw/`: done, SoccerTrack v2 clip `117093`.
3. [x] Detection and tracking prototype on 30 s ([scorefoot/etapes/suivi.py](../src/scorefoot/etapes/suivi.py)): 98.3% of players detected, 2.2 extra people per image, 89.7% identity recall, 20 identifier changes (6 m margin). Details in [07-test-video-analysis.md](07-test-video-analysis.md).
4. Teams from jersey color, then tracking correction:
   - [x] **Track classification** ([scorefoot/equipes/classement.py](../src/scorefoot/equipes/classement.py)): team A, team B, goalkeepers, referee, assistant referees.
   - [x] **Tracking correction from color** ([scorefoot/suivi/correction.py](../src/scorefoot/suivi/correction.py)): cut at swaps between opponents, re-link of the pieces, removal of referees.
   - [x] Validate the thresholds (teams and cutting) on other SoccerTrack v2 clips: done in phases 4.3 and 4.4, on extracts never used for tuning. A full match remains to be tested.
5. [ ] Possession detection and action cutting, then ffmpeg montage of one video per tracking identifier. The montage is done (module A); possession depends on the ball (S5, S6).
6. [ ] Jersey-number OCR and Re-ID to go from "tracking identifier" to "real player". Re-ID was tried and discarded for version 1 (phases 4.7 and 4.8).
7. [x] Accuracy measurement with the SoccerTrack annotations: done (IDF1, criterion A).
8. [ ] Verification cascade with Claude Haiku 5.5 then Claude Opus 5.5, as structured JSON and through the Batch API.
9. [ ] Later: SaaS version (upload, task queue, automatic deletion, terms of service, local data-protection rules).

## Log

| Date | Step |
|---|---|
| 2026-12-21 | Repository made public. Phases 4.5 to 4.13 (see [10](10-refactoring-plan.md)): identity attempts discarded (motion, Re-ID), module A (action alignment, cropped montage, mapping, criterion A 79.2%), ball (generic, temporal tracking, TeamTrack fine-tuning: unsolved). Documentation of the research: [14](14-research-and-results.md). Documentation translated to English |
| 2026-12-05 | Phases 4.1 to 4.4: team diagnosis, smoothed positions (distance 154% → 101%), corrected classification (single central referee, goalkeepers on the pitch, color per image); mean IDF1 0.870 → 0.911 on the 5 reference extracts, validated with no degradation on 4 extracts never seen (118576, 128058). Remaining: IDF1 ≥ 0.90 everywhere, which needs Re-ID |
| 2026-12-05 | Full comparison on Kaggle (7.9 GPU hours): RF-DETR Medium remains the best Apache 2.0 detector (recall 0.991, 0.26 s/image); D-FINE and RT-DETRv2 discarded; tracker to choose in phase 4 (OC-SORT, ByteTrack and C-BIoU close). Detail in `docs/07` |
| 2026-12-05 | Kaggle: a notebook launched by `kaggle kernels push` does not read secrets, and one launched by the MCP does not get its data attached. Standard method adopted: the code is sent as a private dataset (`git archive` + `SOURCE.json`), with no GitHub clone and no secret. Detail in `docs/13` |
| 2026-12-05 | Unified campaigns (`scorefoot campagne`, module `scorefoot.campagne`): same steps and same executor locally and on Kaggle. Notebook templates in `kaggle/`. Old `scripts/kaggle/` removed |
| 2026-12-03 | Feasibility study, creation of the folder, of the Python environment and of the documentation |
| 2026-12-03 | Hugging Face MCP connected. Download of the SoccerTrack v2 clip `117093` and of the tracking annotations |
| 2026-12-03 | Installation of the vision dependencies and of ffmpeg (`imageio-ffmpeg`). MPS GPU and video reading verified |
| 2026-12-03 | Analysis of the test video and first YOLO test: see [07-test-video-analysis.md](07-test-video-analysis.md) |
| 2026-12-03 | `hf auth login` done. Small files of the official repository in `data/raw/soccertrack_v2_officiel/` (actions, ball, calibration). Tracking prototype on 30 s |
| 2026-12-03 | Fix: margin of the coarse filter raised from 2 to 6 m (a player who went to fetch the ball for a throw-in changed identifier). 30 s video redone |
| 2026-12-04 | Documentation update, README added, first git commit and push to GitHub |
| 2026-12-04 | New Mac: repository cloned, `.venv` recreated. Tracking prototype rerun: same results |
| 2026-12-04 | Teams from jersey color: 33 tracks out of 33 correctly classified on 30 s |
| 2026-12-04 | Tracking correction from color: identity recall 98.6%, 22 tracks for 22 players on 30 s |
| 2026-12-04 | Validation on 5 extracts: team classification fails on 118575 and 128057. Minimum typical hue deviation raised to 4, threshold to 3.2, new rule for goalkeepers |
| 2026-12-04 | Refactoring phase 0: verified download of the test data, detection cache (identical results), non-regression test on 5 extracts with a frozen reference |
| 2026-12-04 | Refactoring phase 1: `scorefoot` package in Python 3.12, TOML configuration, data contracts, `manifest.json`, single command. Results identical to the byte, detection included |
| 2026-12-04 | Refactoring phase 2: 41 unit tests, 5 integration tests on a synthetic video, non-regression in pytest, sabotage control. A fragility of the classification found and recorded (`xfail`, phase 4) |
| 2026-12-04 | Phase 3 (in progress): RF-DETR Medium (Apache 2.0) integrated on tiles and float16. Equivalent to YOLO on average on the full pipeline, but criterion not reached on 118575: YOLO stays the default. Control video of identifier changes |
| 2026-12-04 | Trackers: `trackers` 2.6.0 integrated, 12 combinations compared. RF-DETR + C-BIoU: recall at the level everywhere, mean corrected IDF1 equal to the reference (0.871), better headcounts, but identity down on 117093 |
| 2026-12-04 | Move to numpy 2 (scipy 1.13.1 → 1.16.3, then numpy 1.26.4 → 2.3.5), each verified by the tests and the non-regression: identical measures |
| 2026-12-04 | Kaggle connected (MCP and `kaggle` tool, 30 GPU hours per week). First GPU notebook (Tesla T4): detector bench, results identical to the Mac, RF-DETR float16 27% faster than locally |
| 2026-12-04 | The project covers two modules: per-player clips and tactical analysis. Version 1 features in `docs/00-version-1.md`. Costs and legal moved to `docs/later/` (SaaS version) |
