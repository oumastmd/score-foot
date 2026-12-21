# Technical architecture

This diagram describes the complete product. In version 1, the LLM verification cascade (steps 4 to 6) and the automatic deletion (step 8) are postponed: see [00-version-1.md](00-version-1.md). The detector shown below (YOLO) is the original plan; the product detector is now RF-DETR (see [14-research-and-results.md](14-research-and-results.md)).

## Principle

- The image-by-image work is done by **specialized vision models**, fast and cheap.
- A **vision LLM** (Claude) only steps in to verify doubtful clips.
- The **orchestration** is a deterministic pipeline: the steps are always the same, so there is no need for an agent that decides.

## Diagram

```
Match video
   │
   ▼
[1] Preprocessing: shot detection (PySceneDetect),
    removal of replays and close-ups (TV videos)
   │
   ▼
[2] Vision on GPU: detector (players + ball) → tracker
    → team color (K-means) → number OCR → Re-ID (appearance)
   │
   ▼
[3] Event engine: possession → start and end of each action
    → cut with a 2-3 second margin before and after
   │
   ▼
[4] Confidence score per clip
   │
   ├── high confidence ──────────────────────► validated
   │
   └── low confidence ─► [5] Rules + cross-check
                               │
                               ├── consistent ─► validated
                               │
                               └── doubt ─► [6] Claude Haiku 5.5
                                               ├── sure ─► validated or corrected
                                               └── doubt ─► Claude Opus 5.5
                                                     ├── sure ─► validated or corrected
                                                     └── doubt ─► marked uncertain
   │
   ▼
[7] ffmpeg montage: one video per player
   │
   ▼
[8] Automatic deletion of the source video and temporary files
```

## Details of the steps

### 1. Preprocessing
- TV videos: detect shot changes and remove replays, close-ups and crowd shots.
- Tactical camera: often useless, the view is continuous.

### 2. Vision
- **Detection**: a detector trained on football images (players, goalkeepers, referees, ball). Datasets of annotated images exist on Roboflow Universe.
- **Tracking**: ByteTrack, OC-SORT or C-BIoU, which give an identifier to each player from one image to the next.
- **Team**: K-means on jersey color.
- **Number**: light OCR (PaddleOCR for example) on a crop of the player's back, with a vote over several images.
- **Re-identification (Re-ID)**: an appearance vector per player to find him again when he leaves the field of view and comes back. At the start of the match, a reference gallery is built from the sharpest images of each player.
- **Team sheet** (supplied by the user): associates each number with a name.

### 3. Events
- Possession: the player closest to the ball for a minimum number of images.
- Start of the action: taking possession. End: loss of possession (pass, shot, interception).
- Cut with a margin before and after.

### 4. Confidence score
Computed from the confidence of the tracking, of the OCR, of the ball detection, and from the agreement or not between models.

### 5. Rules and cross-check (free)
- the same number cannot appear twice in a team on the same image;
- no "teleportation": the speed must stay realistic;
- the team color must stay stable throughout a track;
- the number must be validated by a vote over several images;
- a possession must last a minimum time;
- if OCR, Re-ID and tracking give the same player, the clip is validated; if they diverge, it goes to level 6.

### 6. Vision LLM cascade (about 10 to 20% of clips)
- We send **Claude Haiku 5.5** 4 to 6 key images **and close-up crops of the ball carrier**, never the whole image alone, because on a TV image a number is a few pixels.
- Answer as **structured JSON**: player, team, number, type of action, confidence level.
- If Haiku is not sure, we go to **Claude Opus 5.5** with a low effort (`output_config.effort: "low"`).
- If both remain uncertain, the clip is marked "uncertain" instead of being delivered with an error.
- As the processing is not real time, use the **Batch API** (50% cheaper).
- Notes on the Claude API, to re-check in the documentation when coding:
  - model identifiers: `claude-haiku-5-5` and `claude-opus-5-5`;
  - on Opus 5.5, thinking cannot be disabled, only the effort is adjustable;
  - forcing a tool (`tool_choice` set to `any` or `tool`) returns a 400 error. Use structured outputs (`output_config.format`) instead.

### 7. Montage
ffmpeg: cutting the clips and concatenating per player, optionally with a title and a timestamp.

### 8. Deletion
Deletion of the source video as soon as the processing ends, and of the clips after download or after 24 hours at most.

### Tactical module
It starts from the same corrected trajectories (in meters) and the ball, without going through the clips:
- minimap: positions projected onto a top-down pitch;
- block and formation: average positions per team and per phase (with or without the ball), grouped into lines;
- pressing: opponent players within a few meters of the ball carrier;
- physical data: distances and speeds computed on the smoothed trajectories.

## Envisaged stack

| Need | Tool |
|---|---|
| Language | Python |
| Detection | RF-DETR (Apache 2.0); YOLO only as an internal control tool |
| Tracking, annotations, football tools | `trackers` and `supervision` from Roboflow (and their football examples in the `roboflow/sports` repository) |
| OCR | PaddleOCR |
| Shot detection | PySceneDetect |
| Montage | ffmpeg |
| Task queue | Celery + Redis, or AWS Step Functions |
| Vision LLM | Claude API (official `anthropic` SDK) |

## Known difficulties

- **TV video**: shot changes, replays, zooms and players out of the field of view break the tracking. The tactical camera is much simpler.
- **Identifier changes** when two players cross.
- **Numbers are often unreadable**: blur, angle, distance.
- **Small and fast ball**, hence often lost by the detector.
- **Expected accuracy without any verification**: about 80 to 90% of correct clips. The cascade is meant to go beyond 95%.
- 2 or 3 reference matches will have to be annotated by hand **only once**, to measure the real accuracy of each level.
