# Analysis of the test video (SoccerTrack v2, clip 117093)

Analysis of December 3, 2026. Images and results in `data/output/analyse_117093/`. Script: [scripts/test_detection.py](../scripts/test_detection.py). (The figures of the sections on teams, correction and phase 4 were measured with the YOLO11m reference detections and ByteTrack, the current default configuration.)

## What the video shows

- Panorama stitched from several fixed cameras, 4096×1080 at 25 fps. The whole pitch is always visible.
- Strong distortion at the edges, and a marked perspective: a player is about 34 px tall at the far side of the pitch and 90 to 110 px near the camera. The median height is 46 px.
- The jerseys are easy to tell apart: light blue for one team, white for the other. The goalkeepers wear yellow and red, the referee black.
- Numbers are readable at mid-distance when the player is seen from behind (one reads for example "39" or "36"), but unreadable at the far side.
- There is a lot of "noise", typical of amateur videos: spectators behind the far touchline, substitutes and staff at the edge of the pitch, spare balls lying outside the pitch, cones.
- The annotations of the clip contain the 22 players on each of the 5,976 images, with a stable tracking identifier. They do not contain the referee, the ball, the team nor the number: this information is in the official (gated) repository.

## YOLO detection test (standard COCO model, image 3000)

| Setting | Players found (IoU ≥ 0.5) | People detected | Time (MPS) |
|---|---|---|---|
| yolo11m, image reduced to 640 px | 3 / 22 | 9 | 0.10 s |
| yolo11m, 1920 px | 21 / 22 | 29 | 0.16 s |
| yolo11m, full resolution 4096 px | 21 / 22 (22 at IoU 0.3) | 42 | 0.22 s |
| yolo11m, 1280 px tiles | 21 / 22 (22 at IoU 0.3) | 43 | 0.39 s |

Conclusions:
1. **Full resolution is needed.** At 640 px, the players are only 7 px tall and the detector misses them.
2. The standard model already finds **all the players**, but also **about twenty extra people** (spectators, staff, referee). It must therefore be filtered with a **pitch mask**.
3. **The ball is the hard part.** The 3 detected balls are spare balls outside the pitch, and the ball of the match was not found on this image. A ball detector trained on football will be needed, plus tracking of the ball over time (interpolation when it disappears).
4. Computing time: about 0.2 s per image on the Mac. That makes about 20 minutes for this 4-minute clip, and about 8 hours for a full 90-minute match if all the images are processed. It is enough for the prototype; production will need a cloud GPU, or processing one image out of two.

## Analysis plan chosen for this type of video

1. **Pitch mask, defined once per video** since the camera is fixed: automatic detection of the grass (green and lines), or 4 corners clicked by the user at upload. Only the people whose feet are on the pitch are kept.
2. **Player detection** at full resolution, then **tracking** (ByteTrack at first). Evaluation against the 22 annotated trajectories.
3. **Teams**: K-means on the color of the upper part of the jersey, removing the green pixels. This gives 2 teams, plus the goalkeepers and the referee as special cases.
4. **Ball**: specialized detector on full-resolution tiles, limited to the pitch mask, with tracking and interpolation.
5. **Pitch coordinates**: go from pixels to meters (homography from the pitch lines). This is necessary because at the far side, 1 px represents much more distance than in the foreground. Possession and speed rules are computed in meters. As the panorama is stitched, a single homography may not be enough.
6. **Possession then actions**: the player closest to the ball, in meters, for a minimum number of images. The clip is then cut with the margin before and after.
7. **Numbers**: OCR only when the player is big enough (more than about 70 px) and seen from behind, with a vote over several images.

## Pitch calibration (file `raw/117093/117093_keypoints.json`)

- 65 points of the pitch (corners, boxes, center circle, lines) with their coordinates in meters on a 105 × 68 m pitch, the origin being the far-left corner. The pixels are **in the same frame as the 4-minute clip**: checked by drawing the points on an image (`data/output/analyse_117093/calibration.jpg`).
- Pixel → meter conversion by "thin plate spline" interpolation, because a single homography does not fit the stitched panorama.
- **Important limit**: at the far side of the pitch, the depth is very squashed, with about 26 pixels for 14 m, i.e. 1 pixel ≈ 0.5 m. The depth position of the far-side players is therefore only accurate to 1 or 2 m. This must be taken into account for possession.
- In the product, this file will not exist. Either the user will have to click a few points of the pitch at upload, or the key points will have to be detected automatically (Roboflow dataset `football-field-detection`).
- The file `camera_intrinsics.npz` contains serialized Python objects (pickle): do not open it with `allow_pickle=True`. It is not needed.

## Tracking prototype ([scorefoot/etapes/suivi.py](../src/scorefoot/etapes/suivi.py))

1. YOLO detection (yolo11m, COCO) at full resolution (`imgsz=4096`), confidence threshold 0.1.
2. Coarse filter: feet within 6 m of the lines. With 2 m, a player who went to fetch the ball for a throw-in (up to 5.4 m outside) disappeared for more than 2 s and came back with a new identifier; fixed on December 3, 2026.
3. ByteTrack tracking (`supervision`), with 2 seconds of memory when a player is lost.
4. **Track filter**: a track is kept if it lasts at least 1 s and stays at least 60% of the time on the pitch (0.5 m margin). The bench and the staff stay outside, whereas a player only leaves briefly.
5. Second pass: annotated video (`suivi.mp4`), with the kept tracks in color and the discarded ones in gray. Trajectories (pixels and meters) in `trajectoires.parquet`, measures in `resume.json`.

Test on 4 s: the extra people go from 12.9 to 1.5 per image thanks to the track filter, without losing a player. The remaining ones are mostly the referee, who will be discarded by color.

### Results on 30 s (750 images, `data/output/prototype_117093/`)

Current version (6 m margin), after the track filter. In brackets, the first version with a 2 m margin:

| Measure (IoU ≥ 0.5) | Result |
|---|---|
| Players detected (recall) | 98.3% (97.9%) |
| Extra people per image | **2.2** (2.2), mostly the referee and the assistant referee. There were 19 before the track filter |
| Identity recall (IDR: share of time each player keeps his main identifier) | 89.7% (88.5%) |
| Identifier changes (22 players, 30 s) | 20 (21) |
| Identifiers per player (mean / max) | 1.6 / 5 (1.7 / 5) |

Time: 0.15 to 0.25 s per image, almost all for YOLO. 30 s of video take 2 to 3 minutes on the Mac.

**The weak point is identity, not detection.** Analysis of the 21 identifier changes of the first version (2 m margin). The one of the player who went to fetch the ball for a throw-in has since been fixed:
- 15 out of 21 happen **at the far side of the pitch**, where the players are small and overlap;
- 8 are **swaps** when two players cross. One player even swapped for a moment with the referee. Several last only 1 to 6 images before coming back;
- 7 are **losses**: the player is lost, then picked up again with a new identifier;
- 6 are returns to the original identifier right after a brief swap.

Planned corrections, from the simplest to the heaviest:
1. **Team color**: swaps between opposing teams and with the referee are forbidden, and the referee is discarded on the way.
2. **Re-linking of track pieces**: the video is processed afterwards, so a track that stops can be linked to another that starts right after, at the same place and with the same color.
3. **Smoothing** of swaps of a few images.
4. **Re-ID and number** for swaps between teammates.
5. Also to test: a tracker that uses appearance (BoT-SORT with Re-ID).

## Teams from jersey color ([scorefoot/equipes/classement.py](../src/scorefoot/equipes/classement.py))

Analysis of December 4, 2026, on the 33 tracks kept by the tracking prototype (30 s). Outputs in `data/output/prototype_117093/`: `equipes.parquet`, `equipes_planche.jpg` (one thumbnail per track, sorted by class), `equipes.mp4` and `equipes_apercu.jpg`, `resume_equipes.json`.

### Method

1. **Color of a detection**: band between 15% and 50% of the box height, at the center of the width, without the grass pixels (green hue). The median color in Lab is taken, one image out of 5.
2. **Color of a track**: median of its detections.
3. **First sorting**: K-means with 2 groups (written with numpy, without scikit-learn), weighted by the duration of the tracks. The lightness L counts 0.35 times less than the hue (a, b). Beyond a distance of 23, a track belongs to no team.
4. **Refinement**: distance measured in "typical deviations" of each team, channel by channel (median and median absolute deviation). Beyond 3.5 typical deviations, the track is a goalkeeper or a referee.
5. **Goalkeeper or referee**: a track outside the teams near a goal (less than 20 m from the line, outside the side corridors) is a goalkeeper, attached to the team that defends this goal. Team A is the one whose players are on average the furthest to the left. Otherwise, it is a referee, or an assistant referee if it stays within 6 m of a touchline.

### Results (30 s)

| Class | Tracks | Present on a typical image |
|---|---|---|
| Team A, players (blue) | 15 | 10 |
| Team A, goalkeeper (yellow) | 1 | 1 |
| Team B, players (white) | 11 | 10 |
| Team B, goalkeeper (red) | 1 | 1 |
| Referee (black) | 1 | 1 |
| Assistant referees | 4 | 1 |

- **33 tracks out of 33 correctly classified**, according to the thumbnail sheet. The annotations of the clip do not contain the teams (they are in `gsr/`, 2.7 GB per half, not downloaded): the check is visual.
- Three of the four "assistant referees" are blurry dark silhouettes along the far touchline, strongly distorted by the edge of the panorama. It is probably the second assistant referee.
- Time: about 7 s for 30 s of video, without the annotated video.

### What was fixed on the way

1. **Single threshold in Lab**: 8 players classified as "referee". White varies enormously in lightness depending on shade and sun (L from 145 to 245), blue much less.
2. **Reduced lightness (× 0.35)**: all the players in white found again, but the assistant referee in black and a blurry silhouette went into the blue team.
3. **Distance in typical deviations per team**: each team tolerates its own variation. The first sorting must stay strict enough to compute this variation on reliable players.

**Limit: the threshold of the first sorting is sensitive.** On this clip, only the values 22 to 24 classify everything correctly: at 21 or less, two players in white in the shade become "referee"; at 25, the assistant referee goes into the blue team. It will have to be validated on other clips, with the teams of `gsr/` as the answer key.

### Color detects identifier swaps, but with noise

For each field player, we check at each image whether the color matches the team of his track ("purity"). The median purity is 83%, and the disagreements form **continuous blocks**. Comparison with the real identity of the annotations:

| Track | Color image by image | Real identity (annotations) | Conclusion |
|---|---|---|---|
| 18 (blue) | blue, then white on the last third | player 19, then player 14 | real swap, well detected |
| 13 (blue) | white at the start, then blue | player 14, then player 4 | real swap, well detected |
| 45 (white) | blue at the start, then white | player 4, then player 14 | real swap, well detected |
| 2, 10, 12 (white) | "blue" blocks at times | a single player from start to end | false alarms: white in the shade |

Color is therefore **reliable per track** and **useful to spot swaps between opponents**, but too noisy image by image to cut a track without precaution. Image-by-image agreement depending on the size of the player: 77% below 45 px tall, 89% between 60 and 80 px.

## Tracking correction from color ([scorefoot/suivi/correction.py](../src/scorefoot/suivi/correction.py))

### Real switches and false alarms

Color score on each image: difference of the distances (in typical deviations) to the two teams, positive when the color resembles the team of the track. Smoothing by a sliding median over 1 s, then search for the blocks where the smoothed score stays negative. Comparison with the real identity of the annotations:

| Blocks | Mean margin | Real identity |
|---|---|---|
| Tracks 13, 18, 45 | **4.4 to 4.8** | change of player (real swaps) |
| All the others (2, 3, 4, 10, 12, 15, 19, 30...) | **2.8 at most** | same player (white in the shade, overlaps) |

Duration does not separate the two cases: some false alarms last more than 5 s. **The margin separates them clearly.** The chosen threshold is 3.5. The proximity of an opponent at the time of the switch does not separate them either: the depth position is too imprecise at the far side of the pitch.

### Method

1. **Cutting**: a player's track is cut when the smoothed score stays negative for at least 1 s with a mean margin of at least 3.5. The exact cut point is the image where the cumulative sum of the raw score changes direction best, in a 1 s window around the edge of the block.
2. **Team of each piece**: sign of the median score of the piece.
3. **Re-linking**: the end of a piece is linked to the start of a piece of the same team that begins at most 3 s later (or up to 15 images earlier: at the switch points, the two pieces of a swap overlap slightly), at a reachable distance (3 m + 8 m/s × gap). Optimal assignment by the Hungarian algorithm, with the distance plus 0.5 per second of gap as the cost. Duplicate images are removed from the previous piece.
4. **Referees and assistant referees removed**, goalkeepers kept as they are. Identifiers renumbered from 1 to 22, by team then by order of appearance.

### Results on 30 s (747 images with detections)

| Measure (IoU ≥ 0.5) | Raw tracking | Without referees | Cutting alone | Cutting + re-linking |
|---|---|---|---|---|
| Players detected (recall) | 98.7% | 98.7% | 98.7% | 98.7% |
| Extra people per image | 2.20 | 0.03 | 0.03 | **0.03** |
| Identity recall (IDR) | 90.1% | 90.1% | 90.2% | **98.6%** |
| IDF1 | 0.86 | 0.91 | 0.91 | **0.99** |
| Identifier changes | 20 | 18 | 19 | **12** |
| Identifiers per player (mean / max) | 1.64 / 5 | 1.59 / 5 | 1.64 / 6 | **1.18 / 2** |
| Tracks | 33 | 28 | 31 | **22** |

The raw tracking figures differ slightly from those of the prototype (89.7%) because the evaluation starts here at image 3, the first one with detections.

- **The re-linking does most of the gain.** The cutting alone changes almost nothing in the measures, but it is essential: without it, the pieces of the same player belong to tracks of different colors and cannot be re-linked.
- Re-links made: 9. They fix the 3 swaps between opponents (before correction, player 14 of the annotations was spread over 3 track pieces, and player 4 over 4) and 6 tracking losses (a player lost then picked up further on with a new identifier).
- **The 12 remaining changes are all glitches of 1 to 3 images**: when two players overlap, the box is briefly attributed to the other, then the identifier comes right back. Over time, each player keeps the same identifier.
- 22 final tracks for 22 players: 10 field players and 1 goalkeeper per team, each present on 705 to 747 images.
- Time: about 9 s for 30 s of video, without the annotated video.

### Limits

- **Thresholds tuned on a single 30 s clip**: cutting margin (3.5), threshold of the first team sorting (23). To validate on other clips and on full halves. (Done afterwards: see phases 4.3 and 4.4 below.)
- **Swaps between teammates** are not corrected by color. On this extract, they are rare and brief. Number OCR or Re-ID would be needed (Re-ID was tried afterwards and discarded, see [14-research-and-results.md](14-research-and-results.md)).
- On a full match, a player can leave the field of view or be replaced: the re-linking limited to 3 s does not link these cases.

## Detector replacement: RF-DETR against YOLO11 (phase 3, December 4, 2026)

YOLO11 (Ultralytics) is under AGPL-3.0, forbidden in the product. Candidate: **RF-DETR Medium** (Roboflow, Apache 2.0), pretrained on COCO. Comparison script: [scripts/comparer_detecteurs.py](../scripts/comparer_detecteurs.py).

### Detection alone (50 images, 10 per extract)

| Configuration | Recall (IoU ≥ 0.5) | Extra people / image | Time / image (Mac) |
|---|---|---|---|
| YOLO11m, 4096 px (reference) | 97.6% | 19 | 0.18 s |
| RF-DETR Medium, whole image (576, 544×2048, 768×2880) | 69 to 72% | 18 to 32 | 0.05 to 0.43 s |
| RF-DETR Medium, whole image 1088×4096 | GPU memory exceeded | | |
| RF-DETR Medium, 1088 px tiles, float32 | 98.8% | 48 | 0.73 s |
| **RF-DETR Medium, 1088 px tiles, float16** | **98.8%** | 48 | **0.35 s** |
| RF-DETR Large, 1088 px tiles | 98.6 to 98.7% | 48 | 0.41 to 0.80 s |

- On the whole image, RF-DETR shrinks the image too much: the far-side players disappear. **Tiles are essential.**
- The optimized predictor of RF-DETR is frozen at its training resolution: the model must be created directly at 1088 px. Half precision divides the time by 2.1 without changing the recall.
- The Large model brings nothing over Medium.
- In RF-DETR, the "person" class is 1 (0 in YOLO).

### Full pipeline (5 extracts of 30 s)

First version: the non-regression refuses (27 degraded measures). Cause found: a player cut by the edge of a tile is detected there with a truncated box, in addition to his whole box in the neighboring tile (overlap too small for the duplicate suppression). Fix: remove, in each tile, the boxes that touch an inner edge (the 128 px overlap is wider than a player). Unit test: 2 boxes without the fix, 1 with.

| Extract | Recall YOLO → RF-DETR | Raw IDF1 | Corrected IDF1 | ID changes (corrected) | Headcount gap |
|---|---|---|---|---|---|
| 117093, 0:00 | 98.3 → 98.5% | 0.863 → **0.869** | 0.974 → 0.885 ❌ | 14 → 33 ❌ | 0 → 4 ❌ |
| 117093, 2:00 | 92.1 → 91.8% | 0.704 → **0.711** | 0.868 → 0.849 | 53 → **25** | 2 → 4 |
| 118575, 0:00 | 88.6 → **86.4%** ❌ | 0.696 → 0.678 | 0.773 → 0.756 | 44 → 61 | 8 → **4** |
| 128057, 0:00 | 98.1 → 98.3% | 0.878 → **0.879** | 0.779 → **0.869** | 7 → 22 | 11 → **4** |
| 132877, 0:00 | 97.9 → 97.7% | 0.924 → 0.911 | 0.955 → **0.975** | 12 → 14 | 2 → **0** |

(Recall here = players found **after** the tracking and its filters, hence values different from the previous table.)

- **Mean corrected IDF1: 0.870 (YOLO) against 0.867 (RF-DETR)**: equivalent on average, but very different depending on the extract.
- **Phase 3 criterion not reached**: on 118575, the recall after tracking drops by 2.2 points (the criterion tolerates 1 point), whereas the detection alone was better there (97.7% against 95.9%). The RF-DETR detections are therefore less well kept by the tracking.
- **Headcounts per team improve on 3 extracts** but degrade on 117093, the extract on which the team thresholds had been tuned.
- Two hypotheses tested and **rejected**: (1) confidence scores ill-suited to the tracking: at the 0.25 threshold, RF-DETR keeps 99.2% of the players (YOLO 99.1%) and proportionally fewer false detections; (2) boxes of another shape: gap to the annotated box of 1 to 2% for both detectors.

**Provisional decision**: RF-DETR is available (`moteur = "rfdetr"`), but YOLO stays the default detector and the non-regression reference as long as RF-DETR does not reach the criterion on all the extracts. Next: compare the trackers of `trackers` (ByteTrack, OC-SORT, BoT-SORT) with **both** detectors, then make the team classification robust (phase 4), instead of tuning its thresholds for a single detector.

## Tracker comparison (phase 3.4, December 4, 2026)

`trackers` 2.6.0 library (Apache 2.0) integrated (setting `suivi.tracker`). Script: [scripts/comparer_trackers.py](../scripts/comparer_trackers.py). 6 trackers × 2 detectors × 5 extracts, from the cached detections.

Two pitfalls avoided before the measurement:
- `trackers` also returns untracked detections (identifier `-1`): they are removed;
- its "sure detection" threshold is 0.6 by default: a person detected below 0.6 is never tracked there. It is aligned to 0.25 (`suivi.seuil_confiance_haute`).
- Discovery on the current tracker: the `supervision` ByteTrack internally adds 0.1 to the activation threshold; a track is only born from a score of 0.35 (backed by unit tests).

Averages over the 5 extracts:

| Detector / tracker | Recall after tracking | Raw IDF1 | Corrected IDF1 | ID changes | Headcount gap |
|---|---|---|---|---|---|
| YOLO11m / ByteTrack `supervision` (reference) | 95.0% | 0.813 | 0.870 | 26.0 | 4.6 |
| YOLO11m / OC-SORT | 95.3% | 0.819 | 0.873 | 22.2 | 4.0 |
| YOLO11m / C-BIoU | 96.4% | 0.820 | 0.873 | 21.4 | 4.0 |
| YOLO11m / BoT-SORT (no camera compensation) | 95.8% | 0.811 | 0.866 | 23.8 | 3.8 |
| YOLO11m / ByteTrack `trackers` | 96.3% | 0.806 | 0.858 | 32.4 | 4.2 |
| YOLO11m / SORT | 96.3% | 0.755 | 0.830 | 32.4 | 5.8 |
| RF-DETR / ByteTrack `supervision` | 94.5% | 0.809 | 0.867 | 31.0 | 3.2 |
| RF-DETR / OC-SORT | 96.2% | 0.814 | 0.866 | 32.2 | 2.8 |
| **RF-DETR / C-BIoU** | **95.9%** | 0.796 | **0.871** | 26.0 | **2.8** |
| RF-DETR / BoT-SORT | 95.5% | 0.780 | 0.854 | 25.8 | 4.0 |
| RF-DETR / ByteTrack `trackers` | 95.9% | 0.794 | 0.808 | 44.2 | 3.8 |
| RF-DETR / SORT | 95.6% | 0.768 | 0.822 | 37.8 | 2.6 |

**RF-DETR + C-BIoU** is the best combination without an AGPL license:
- **phase 3 criterion reached on the recall**: at least equal to the reference on each of the 5 extracts (118575: 90.1% against 88.6%);
- mean corrected IDF1 equivalent (0.871 against 0.870); headcounts per team clearly better (gap 2.8 against 4.6);
- **but identity regresses on 117093**: corrected IDF1 0.868 against 0.974 at 0:00, 0.843 against 0.868 at 2:00; raw IDF1 lower on 3 extracts. The control video of 117093 at 0:00 counts 21 identifier changes (10 brief glitches, **11 lasting**) against 14 (10 brief, 4 lasting) for the reference.

No combination dominates on all the extracts. Conclusion: the RF-DETR + C-BIoU pair is ready to become the working pipeline, but it does not yet reach the reference on identity in the tight groups of 117093 (phase 4: smoothing, speed control, Re-ID).

## Full comparison on Kaggle: RF-DETR, D-FINE, RT-DETRv2 (December 5, 2026)

Campaign `data/campagnes/20261205-0137-kaggle-v1/` on a Tesla T4 GPU (7.9 GPU hours). Bench: 50 images (10 per reference extract). Full pipeline: 5 extracts × 6 detectors × 3 trackers.

**Detector bench** (recall at IoU 0.5; "extra" = detections outside the annotations, mostly spectators and substitutes, removed afterwards by the pitch filter):

| Detector (1088 tiles) | License | Recall | Extra / image | s / image (T4) |
|---|---|---|---|---|
| **RF-DETR Medium, float16** | Apache 2.0 | **0.991** | 47 | **0.26** |
| RF-DETR Large, float16 | Apache 2.0 | 0.989 | 47 | 0.25 |
| D-FINE X (COCO) | Apache 2.0 | 0.984 | 65 | 1.76 |
| D-FINE X (COCO), 640 tiles | Apache 2.0 | 0.989 | 102 | 1.49 |
| D-FINE X (COCO), 640 input | Apache 2.0 | 0.983 | 63 | 0.69 |
| D-FINE L (COCO) | Apache 2.0 | 0.981 | 63 | 1.02 |
| D-FINE X (Objects365 → COCO) | to check | 0.980 | 58 | 1.76 |
| RT-DETRv2 R50 | Apache 2.0 | 0.953 | 69 | 1.26 |
| YOLO11m 4096 (reference) | AGPL | 0.976 | 19 | 0.37 |

**Full pipeline** (mean of the 5 extracts, IDF1 after correction by color):

| Detector | Best tracker | Corrected IDF1 | Identifier changes | Headcount gap |
|---|---|---|---|---|
| YOLO11m (reference) | OC-SORT | 0.887 | 18.0 | 3.6 |
| **RF-DETR Medium** | OC-SORT | **0.881** | 30.0 | 3.0 |
| RF-DETR Medium | ByteTrack (supervision) | 0.881 | 32.8 | 2.4 |
| RF-DETR Medium | C-BIoU | 0.865 | 28.0 | 4.8 |
| D-FINE X (COCO) | ByteTrack | 0.848 | 34.2 | 4.0 |
| D-FINE L (COCO) | ByteTrack | 0.843 | 33.8 | 3.6 |
| RT-DETRv2 R50 | ByteTrack | 0.777 | 43.8 | 6.0 |

Conclusions:
- **RF-DETR Medium remains the best detector under Apache 2.0**: best recall, 3 to 7 times faster than D-FINE, fewer false detections, and the best tracking. D-FINE (all variants) and RT-DETRv2 are discarded. RF-DETR Large brings nothing over Medium.
- **Tracker: no clear winner** among OC-SORT, ByteTrack and C-BIoU with RF-DETR (0.865 to 0.881); the order changes depending on the extract. The choice will be made in phase 4 on extracts never used for tuning (no overfitting).
- **Remaining gap with YOLO**: mostly the number of identifier changes (30 against 18). This is the subject of phase 4 (robust teams, Re-ID).
- **Mac / Kaggle reproducibility**: the YOLO non-regression on Kaggle differs slightly from the reference measured on the Mac (6 measures out of tolerance, including 118575 and 128057), although the code is the same: different GPU computation (CUDA against MPS). `tests/regression/reference.json` is only valid for the Mac; on Kaggle, Kaggle campaigns must be compared with each other.
- **YOLO11x quality control** (150 images, 3,300 annotated players): 23 blind spots of RF-DETR (A, 0.15 per image, mostly tight players on 118575), 47 players missed by both (B), 1,654 people seen by both but absent from the annotations (C, mostly off the pitch), 627 isolated detections of RF-DETR (D). Sheets in `qualite/2026-12-05/` of the campaign, to review by hand.

## Why the team classification fails on 118575 and 128057 (phase 4.1, December 5, 2026)

Tool: [scripts/diagnostic_equipes.py](../scripts/diagnostic_equipes.py). The annotations do not give the team but the identity of the 22 players: our tracks are matched to the annotated players and we look at which class each real player was put in (YOLO11m + ByteTrack tracking of `data/output/validation/`).

| Extract | Real players classified "referee" | Share of a player's images put in referee | Players shared between A and B |
|---|---|---|---|
| 117093:0 | 0 | 0% | 2 |
| 117093:120 | 0 | 2% | 4 |
| 118575:0 | **3** | **14%** | 2 |
| 128057:0 | **5** | **23%** | 0 |
| 132877:0 | 0 | 0% | 0 |

**Main cause: any player a bit far from the color of his team becomes "referee".** The refinement (`classement.py`, step 2) keeps in a team the tracks within 3.2 typical deviations of its median color; everything else is "goalkeeper or referee". Now:
- the typical deviation is measured on the **core** of the team, which shrinks at each pass: on 128057, the blue team keeps only 7 players, its deviation drops to the imposed minimum (8 / 4 / 4 in Lab), and the real threshold is only about 13 hue units;
- the real variation of a single jersey is larger: **sun and shade** (L from 63 to 119 for the blues of 128057, a white at L 158 instead of 222 in the shade) and video compression;
- nothing limits the number of referees: the rule accepts 7, whereas there is only **one** central referee on the pitch. On the 128057 sheet, the "referee" row contains 5 blue players, 1 white player in the shade and a single real referee (in black). On 118575: 2 beige players in the sun and 3 blue ones.

On 117093 and 132877, the jerseys are very different and the lighting more even: the margin is enough, hence the success on these extracts only (the thresholds had been tuned there).

**Secondary cause: people off the pitch become goalkeepers.** On 128057, 3 people sitting on the bench (Y ≈ −0.4 m) are attached to goalkeeper B by the rule "same color, same side", which does not check that they are on the pitch.

**Outside classification: some tracks mix two players** (share of images of the main player 0.5 to 0.7 on a few tracks of 118575). This is a tracking defect (identifier swap), handled by the correction and by step 4.2 (impossible speed).

**Leads for 4.3 (general method, no per-extract tuning)**:
1. Decide "team A or B" by **comparing the two distances** (the closest wins, with a margin), not by an absolute threshold.
2. Only call "referee" the tracks far from **both** teams, and **at most one central referee present at a time** (football constraint).
3. Make color less sensitive to shade: reduced weight of L at the refinement too, or normalization by the lightness of the neighboring grass.
4. Goalkeepers and attached pieces: only on the pitch (not on the touchline nor on the bench).

## Smoothed positions and speeds (phase 4.2, December 5, 2026)

Code: [scorefoot/suivi/lissage.py](../src/scorefoot/suivi/lissage.py), applied to the corrected trajectories (columns `X_lisse`, `Y_lisse`, `vitesse_m_s` of `trajectoires_corrigees.parquet`). The raw positions `X_m`, `Y_m` do not change: identical non-regression.

**Measure 1: cutting on "impossible speed" is not useful to find identity swaps.** On the 5 extracts (78,223 images of well-tracked players, 134 real swaps):

| | Median speed | p99 | p99.9 |
|---|---|---|---|
| Image to image (0.04 s), normal images | 3.1 m/s | 25 m/s | 72 m/s |
| Over 0.2 s, normal images | 2.5 m/s | 12.4 m/s | 23.6 m/s |
| Over 0.2 s, **at the real swaps** | **3.7 m/s** | | |

An identity swap happens when two players cross, so side by side: there is no position jump. A cut at 12 m/s over 0.2 s would have made 889 false cuts for 4% of the swaps found. **Decision: no cut on speed.** Swaps remain the job of the color correction and, later, of Re-ID.

**Measure 2: position noise inflates the distance covered by half.** The ground point jitters (box that changes size when a player is hidden, 1 pixel ≈ 0.5 m at the far side of the pitch).

| Smoothing | Distance / annotated distance | Position error p90 |
|---|---|---|
| None | 154% | 0.40 m |
| **Median then mean over 5 images (chosen)** | **101%** | **0.40 m** |
| Median then mean over 9 images | 93% | 0.44 m |
| Mean over 13 images | 93% | 0.47 m |

The reference is the distance of the annotations slightly smoothed (0.2 s), because the annotated boxes jitter too. The ends of tracks are extended by symmetry so as not to pull a moving player toward the inside, and a gap of more than 5 images cuts the smoothing.

**Result on the corrected trajectories**: 127 to 238 m/min instead of 217 to 325 m/min; mean speed 1.9 to 3.7 m/s, p99 7.6 to 11 m/s. **Limit**: there remain peaks above 10 m/s (604 images over the 5 extracts, about 1.5%); 28% are near a gap or a re-link (badly joined pieces), the rest comes from boxes deformed for several images. The physical-data part (B5) will have to exclude these peaks before computing sprints and top speed.

## Classification fix and validation on extracts never seen (phases 4.3 and 4.4, December 5, 2026)

**General method (4.3)**, in [scorefoot/equipes/classement.py](../src/scorefoot/equipes/classement.py):
1. **A single central referee**: among the special cases left on the pitch, the one furthest from both teams, then the pieces of the same color that do not overlap it in time (at most 15 images).
2. **Goalkeepers and attached pieces only on the pitch**: people on the bench no longer become goalkeepers.
3. **All the other special cases join the closest team** (players in the sun or in the shade).
4. **Team color for the image-by-image scores** (purity, correction): typical deviation measured on all the images of the team's players (`ecart_couleur = "images"`), which include sun, shade and postures. On the track medians alone, a shadow made a player switch to the other team and the correction wrongly cut him.

Three variants of this last point were compared: A (track medians, original method), B (all images), C (all images for lightness only). The choice was made on **extracts never used for tuning** (4.4), with [scripts/valider_variantes.py](../scripts/valider_variantes.py): a single tracking per extract, then each variant.

**Corrected IDF1, 5 reference extracts**:

| Version | 117093:0 | 117093:120 | 118575 | 128057 | 132877 | Mean |
|---|---|---|---|---|---|---|
| Before (reference) | 0.974 | 0.868 | 0.773 | 0.779 | 0.955 | 0.870 |
| A | 0.974 | 0.867 | 0.821 | 0.902 | 0.955 | 0.904 |
| **B (chosen)** | **0.992** | **0.869** | 0.785 | **0.955** | 0.955 | **0.911** |
| C | 0.974 | 0.864 | 0.806 | 0.953 | 0.955 | 0.910 |

Headcount gap: 11 → 0 on 128057, 8 → 2 on 118575, unchanged elsewhere. No real player classified as referee any more on these extracts.

**Corrected IDF1, 4 extracts never seen** (118576 and 128058, at 0:00 and 2:00):

| Version | 118576:0 | 118576:120 | 128058:0 | 128058:120 | Mean |
|---|---|---|---|---|---|
| Old code | 0.737 | 0.925 | 0.990 | 0.704 | 0.839 |
| A | 0.737 | 0.914 | 0.990 | 0.708 | 0.837 |
| **B (chosen)** | 0.749 | **0.968** | 0.972 | 0.695 | **0.846** |
| C | 0.737 | 0.925 | 0.990 | 0.704 | 0.839 |

Honest reading:
- On these extracts, the old classification already almost never made mistakes (1 player classified as referee, identical headcounts in all the versions): the new method **degrades nothing** where the old one worked, and fixes the failure cases.
- B is the best variant on both sets, but the gap with C is small (2 extracts won, 2 lost on the ones never seen).
- **Identifier changes**: they increase on 118575 and 128057 (7 → 9 on 128057), because the players previously removed as referees are now tracked and counted; the IDF1, which measures everything together, clearly progresses. Non-regression reference updated with B.
- **End-of-phase-4 goal not yet reached** (IDF1 ≥ 0.90 everywhere): 118575 (0.785), 118576:0 (0.749) and 128058:120 (0.695, 161 identifier changes) stay low. The remaining defect is no longer the classification but **the tracking itself** (identity swaps between players who cross): that is the job of Re-ID. On 118576:0, 1.8 extra people per image (touchline) remains to be understood. (Later: the extra people were explained and mostly fixed in phase 4.6, and Re-ID was tried and discarded, see [14-research-and-results.md](14-research-and-results.md).)

## Data of the official repository (access accepted)

These annotations are not used by the product, which only receives the customer's video. They serve as an **answer key**: our pipeline is run on the video, then automatically compared with this data to measure the accuracy of each step. This replaces the manual annotation of reference matches planned in [02-technical-architecture.md](02-technical-architecture.md).

- `bas/`: all the ball actions (12 classes: `PASS`, `HIGH PASS`, `DRIVE`, `THROW IN`, `OUT`, etc.), with the image, the team and the identifier of the player. Example: `{"label": "PASS", "frame": 17, "team": "right", "player_id": "467351"}`. It is **exactly the expected output of our product**, hence the direct measure of the correctness of the clips.
- `gsr/`: on each image, the team, the number, the role and the position in meters of each player. Serves to check the teams, the number OCR and the Re-ID.
- `ball/`: the ball trajectory. **Warning**: it is reconstructed by straight-line interpolation between the annotated actions, and does not measure the ball on each image. It stays approximate to evaluate a ball detector.
- `raw/`: the calibration of each match (65 pitch key points, distortion maps). Serves to go from pixels to meters during the evaluation.
- CC BY 4.0 license: it can also be used to fine-tune our models, unlike SoccerNet.
- Resolved on December 7, 2026: the position of the 4-minute clip (`mot/clips`) in the half was found with the ball and the players, which aligns the `bas/` actions on the images of the clip (see [14-research-and-results.md](14-research-and-results.md), module A).

## Why we keep this resolution

4096×1080 is a good resolution: with YOLO at full resolution, the 22 players are found. The problem came from the reduction to 640 px done by default, not from the video. The players look small because the camera films the whole pitch: it is the principle of a tactical camera, and it will also be the case for customers' videos (Veo in panoramic 4K, phone on a tripod in 1080p, often worse). Developing on an easier video would give a system that works in tests and fails at customers'. Later, on the contrary, it will have to be tested on a lower-quality video, for example a phone in 1080p.
