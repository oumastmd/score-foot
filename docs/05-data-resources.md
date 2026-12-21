# Resources: test videos

All these datasets contain **video files**, not only code. They are reserved for **tests and development**. Check the license of each one before any commercial use.

## Tactical camera

### SoccerTrack (University of Tsukuba, CVPR 2022 CVSports workshop)
- A fixed **wide-angle fisheye** camera over the whole pitch, plus **drone** videos seen from above.
- Annotations: boxes around the players, identifier and team, which allows measuring the quality of the tracking.
- Short sequences, ideal for a first test. It is the closest to a Veo-type camera.
- Download: [kaggle.com/datasets/atomscott/soccertrack](https://www.kaggle.com/datasets/atomscott/soccertrack). A Kaggle account is needed, then the **Download** button or the Kaggle API with a token.
- Code: [github.com/AtomScott/SoccerTrack](https://github.com/AtomScott/SoccerTrack).
- Dataset license: not stated on the GitHub page; the Kaggle page says LGPL 3.0 (see the table at the end of this file).

### SoccerTrack v2 (2025, same authors): **used, on Hugging Face**
- 10 university matches filmed by a **fixed panoramic camera** covering the whole pitch, at 25 fps and in 4K (most clips are 4096×1080).
- **CC BY 4.0 license**: sharing and adaptation allowed, including for commercial use, **provided the authors are cited** (paper [arXiv:2508.01802](https://arxiv.org/abs/2508.01802)). To confirm in [LICENSE-DATA](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA) before any use in the product.
- Official repository: [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2). It is **gated** (automatic approval) and contains:
  - the full 45-minute halves, about 3.3 GB each;
  - game-state annotations (`gsr/`, about 2.7 GB of JSON per half, with numbers, roles and teams);
  - annotations of ball actions linked to players (`bas/`), very useful to validate our action detection;
  - a 4-minute clip per match (`mot/clips/`).
- **Non-gated** mirror: [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2). It contains the same 4-minute clips, byte for byte, with the tracking boxes in Parquet.
- **Downloaded** into `data/raw/soccertrack_v2/`: the clips and the annotations. Command used:
  ```
  .venv/bin/hf download trackbench/soccertrack_v2 videos/117093.mp4 --repo-type dataset --local-dir data/raw/soccertrack_v2
  ```
- **Downloaded from the official repository** into `data/raw/soccertrack_v2_officiel/`, after the user accepted the terms and ran `hf auth login`: actions (`bas/`), ball (`ball/`), reference tracking (`mot/`) and calibration (`raw/`) of the 6 matches used. The heavy files (`gsr/`, full halves, `tracker_box_data.xml`) were not downloaded. Command used (example for one match):
  ```
  .venv/bin/hf download atomscott/soccertrack-v2 bas/117093/117093_12_class_events.json ball/117093_1st_ball.npz ball/117093_2nd_ball.npz raw/117093/117093_keypoints.json mot/117093.txt --repo-type dataset --local-dir data/raw/soccertrack_v2_officiel
  ```
  With `hf download`, when file names are given, the `--include` option is ignored: the files must be listed directly. (In zsh, a variable holding the list must be expanded with `${=VAR}`, otherwise it is passed as a single argument.)

### TeamTrack (2024, same authors)
- Extended version of SoccerTrack: football, basketball and handball, whole pitch.
- [atomscott.github.io/TeamTrack](https://atomscott.github.io/TeamTrack), paper [arXiv:2404.13868](https://arxiv.org/abs/2404.13868).
- Used for the ball-detector attempt (see the table at the end of this file).

### Alfheim (University of Oslo and Simula, Tromsø stadium in Norway)
- 3 fixed cameras plus a **panoramic view** of the whole pitch, on **full matches**.
- Real player positions measured by sensors, which provides a reference to evaluate the tracking.
- [datasets.simula.no/alfheim](https://datasets.simula.no/alfheim/). Site not verified (certificate error with the web-reading tool): open it in a browser.

## Wide shot close to TV

### DFL Bundesliga Data Shootout (Kaggle, 2022)
- Bundesliga matches in a wide shot that follows the play, without shot changes or replays.
- A good middle ground between the tactical camera and TV. Roboflow's football demos use extracts of this type.
- [kaggle.com/competitions/dfl-bundesliga-data-shootout/data](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/data): accept the competition rules, then **Download All**.
- Details (number of videos, duration, size) not verified: the Kaggle page cannot be read without a browser.

## TV

### SoccerNet (550 matches)
- 500 + 50 TV matches from 6 European leagues, as `.mkv` at 25 frames per second, in 720p or 224p.
- Useful subsets:
  - **Tracking**: tracking of players, referees and ball on extracts of the main camera;
  - **Jersey Number**: jersey numbers, to train the OCR;
  - **Re-Identification**: matching players between action images and replays;
  - **Game State Reconstruction**: position, team and number of each player.
- Access: [soccer-net.org/data](https://www.soccer-net.org/data). Data hosted on Hugging Face.
  1. Create a Hugging Face account. **Done** by the user.
  2. Accept the **SoccerNet NDA** on the Hugging Face dataset page. It is up to the user to do it.
  3. `.venv/bin/hf auth login`, run **by the user**, with a read token.
  4. Download with the `SoccerNet` package, which downloads from Hugging Face by default.
- **Warning**: the NDA limits use to research. Never in the commercial product.

## Annotated images (to train detection)

Roboflow Universe:
- players: [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)
- ball: [football-ball-detection](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg)
- pitch key points: [football-field-detection](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)

## Our own videos (recommended in the long run)

Film a match of a local academy with a phone on a tripod placed high, at the middle of the pitch, **with the agreement of the club and of the parents**. It is the type of video of the future customers, and we own it: it is the only source usable to improve the product's models.

## YouTube

Many clubs publish full matches filmed with a Veo or Pixellot camera (possible searches: "Veo full match", "full match tactical camera"). These videos belong to the clubs, and YouTube's rules forbid downloading them without permission: ask the club for its agreement.

## Recommended order

1. SoccerTrack, for a quick test.
2. Alfheim, for a full match.
3. DFL, then SoccerNet, for the move to TV.
4. Our own videos.

## Annotated ball images: candidates to fine-tune the detector (December 7, 2026)

Need (S5): ball boxes on tactical-camera images, to fine-tune RF-DETR (the ball is about 10 px tall in our panoramas). Each license must be confirmed before use (rule of [09-licenses.md](09-licenses.md)).

| Dataset | Content | Announced license | Verdict |
|---|---|---|---|
| **TeamTrack** (Kaggle `atomscott/teamtrack`, same authors as SoccerTrack v2) | Football in 8K fisheye side view (`soccer_side`, 30 min) and drone view (`soccer_top`, 30 min): 1,242,000 boxes per view, exactly **23 per image** at 30 fps (22 players + **the ball**), 30-second MOT clips (`gt.txt` of about 0.56 MB, video of about 14 MB) | **MIT** (Kaggle page). The dataset website is CC BY-SA 4.0: not to be confused with the data | ✅ Best candidate: same type of camera (fixed, whole pitch), permissive license. **Verified on Dec 7, 2026** on a clip: track 22 is the ball (boxes from 9 × 8 to 21 × 17 px in a 6,500 × 1,000 image, the size of our balls), annotated on all 750 images, including when hidden behind a player (the box is then an estimate). **Used on Dec 8, 2026** for a fine-tuning attempt (result in [14-research-and-results.md](14-research-and-results.md)). **Remaining**: the real license of the data (MIT on Kaggle, CC BY-SA 4.0 on the website) |
| **SoccerTrack v1** (Kaggle `atomscott/soccertrack`, 6.8 GB) | Same cameras (8K fisheye and 4K drone), "Ball tracking ✅, Bounding box ✅", 82,800 images and 2,484,000 boxes | **LGPL 3.0** (Kaggle page): a software license applied to data, effect on a fine-tuned model uncertain | ⚠️ Legal review before any use |
| "Football ball" datasets on Roboflow Universe | Varied images, often TV; several under CC BY 4.0 or public domain, empty descriptions | To read on each page | ⚠️ Different domain (bigger ball), complement only |
| SoccerNet (including the Voxel51 "MIT" copy) | Annotated ball | Research NDA | ❌ Forbidden in the product (project rule); the MIT mention of the copy does not change the original NDA |
| Open Soccer Ball Dataset (IEEE DataPort) | Ball seen by a humanoid robot | IEEE login | ❌ Unrelated domain |

Sources: Kaggle pages [TeamTrack](https://www.kaggle.com/datasets/atomscott/teamtrack) and [SoccerTrack](https://www.kaggle.com/datasets/atomscott/soccertrack), [TeamTrack](https://atomscott.github.io/TeamTrack) website.
