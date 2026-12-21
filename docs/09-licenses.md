# Licenses of tools and data

Project rule: **the product must be able to be commercial and closed.** No dependency of the product may force us to publish our code (AGPL, code-linked GPL, "non-commercial" licenses, research NDAs).

Checked on December 4, 2026 on PyPI and the official pages. This is not legal advice: reread each `LICENSE` file before the commercial launch, and have a lawyer validate.

## ⚠️ Current problem: Ultralytics YOLO is under AGPL-3.0

The prototype uses `ultralytics` (YOLO11) for detection. According to Ultralytics, the **AGPL-3.0** license covers the code **and the models trained with it**, including models fine-tuned on our data. A closed SaaS service that uses it must either publish **all** its source code, or buy an **Enterprise license** (price on quote). Ultralytics explicitly mentions "SaaS platforms, APIs or cloud systems that use YOLO behind the scenes".

**Decision:** Ultralytics stays allowed for local research, as an internal quality-control tool only. **It must not enter the product.** It is being replaced by an Apache 2.0 detector (see the plan in [10-refactoring-plan.md](10-refactoring-plan.md)).

## Register

| Component | Use | License | Commercial product | Remarks |
|---|---|---|---|---|
| `ultralytics` (YOLO11) | Detection (current research reference) | AGPL-3.0 | ❌ No, unless an Enterprise license | To replace |
| **RF-DETR** (`rfdetr`, Roboflow) | Detection, candidate no. 1 | Apache 2.0 (Nano to Large sizes) | ✅ Yes | The XL and 2XL sizes are under another license (Platform Model License): **do not use them**. Python ≥ 3.10 |
| **D-FINE**, **DEIM** | Detection, candidates no. 2 | Apache 2.0 | ✅ Yes | Check the `LICENSE` of the official repositories and weights |
| `supervision` (Roboflow) | Boxes, video annotations, tools | MIT | ✅ Yes | Its `ByteTrack` is deprecated (removed in 0.30). Python ≥ 3.10 for recent versions |
| **`trackers`** (Roboflow) | Tracking: SORT, ByteTrack, OC-SORT, BoT-SORT | Apache 2.0 | ✅ Yes | Replacement of the `supervision` ByteTrack. Python ≥ 3.10 |
| `boxmot` (StrongSORT, Deep OC-SORT...) | Tracking with Re-ID | AGPL-3.0 | ❌ No | Suggested by another agent: **to avoid** |
| `torchreid` (OSNet) | Appearance Re-ID | MIT (code) | ✅ Probable | Check the license of the pretrained **weights**: they are trained on person datasets with often academic terms. Safer: retrain on our data |
| `sahi` | Tile inference (small objects) | MIT | ✅ Yes | Python ≥ 3.10 |
| PaddleOCR | Number OCR (later) | Apache 2.0 | ✅ Yes | Check the dependency tree |
| PARSeq | Number OCR (alternative) | Apache 2.0 (mostly) | ✅ Yes | |
| PyTorch, torchvision | Computation | BSD | ✅ Yes | |
| OpenCV (`opencv-python`) | Video reading, images | Apache 2.0 | ✅ Yes | |
| numpy, pandas, scipy, pyarrow | Computation, data | BSD / Apache 2.0 | ✅ Yes | |
| `imageio-ffmpeg` (ffmpeg binary) | Video writing | BSD package, ffmpeg binary probably **GPL** (with libx264) | ✅ On our servers | The GPL only applies in case of **distribution**. Using ffmpeg on our servers is allowed. If we ever distribute software (a desktop application), an LGPL ffmpeg without libx264 will be needed (for example with OpenH264) |
| `huggingface_hub` | Dataset download | Apache 2.0 | ✅ Yes | Development tool |
| PnLCalib, Sportlight (calibration) | Automatic calibration (later) | Paper CC BY 4.0, **code not verified** | ❓ | Read the `LICENSE` of the repositories before use |

## Training and test data

| Data | License | Train a product model | Remarks |
|---|---|---|---|
| **SoccerTrack v2** | CC BY 4.0 (videos and annotations), MIT (code) | ✅ Yes, citing the authors | Our main test set. Contains players, goalkeepers, referees, teams, numbers (`gsr/`) and actions (`bas/`). Checked on December 4, 2026 in [LICENSE-DATA](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA): commercial use allowed, with no additional restriction. The official repository and the `trackbench/soccertrack_v2` mirror both display CC BY 4.0, and gated access adds no condition. University matches filmed with the agreement of an ethics committee and the consent of the players, without names. Obligations: cite the authors, give the link to the license, state our modifications. Do not use these images in our marketing |
| SoccerNet | NDA, research only | ❌ No | Never in the product |
| Roboflow Universe (football) | Varies by author, often CC BY 4.0 | ✅ Only if CC BY 4.0 or more permissive | Check the license of **each** dataset |
| COCO (pretrained detector weights) | Annotations CC BY 4.0, Flickr images under various licenses | ✅ Common industry use | Standard starting point, to fine-tune on our data |
| TeamTrack | MIT on Kaggle; website CC BY-SA 4.0 | ⚠️ To clarify | Used for a research attempt only (ball detector) |
| Our own videos | Belong to us, with agreement of the club and parents | ✅ Yes | The best source in the long run |
| Customers' videos | Belong to them | ❌ Never for training | Project decision (GDPR) |

## Log of the resources actually used

This log lists **everything the project downloaded or used**, with the date and the use. It serves as proof of provenance (investors, customers, lawyer). **Every new resource is added here on the day it is used.**

### Finding as of December 4, 2026

- **Data**: the project only used **public data under the open license CC BY 4.0** (SoccerTrack v2). This license allows commercial use and model training, with no additional restriction. **The only obligation: cite the authors**, which [CREDITS.md](../CREDITS.md) does.
- **No data under NDA, "research only" or without a license was downloaded.** SoccerNet is installed as a library, but its NDA was not accepted and none of its videos was downloaded.
- **No customer video and no YouTube video** was used.
- **A single reservation, on the models side**: the research prototype uses the YOLO11 weights of Ultralytics, under AGPL-3.0. They must be replaced before any commercial use (phase 3 of [10-refactoring-plan.md](10-refactoring-plan.md)). No model had yet been trained or fine-tuned by us.

### Data

| Date | Resource | Files | Source | License | Use | Obligation |
|---|---|---|---|---|---|---|
| Dec 3, 2026 | SoccerTrack v2 (mirror) | `videos/117093.mp4`, `annotations/boxes.parquet`, `sequences.parquet` | [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2), public | CC BY 4.0 | Tests and accuracy measurement | Citation |
| Dec 3, 2026 | SoccerTrack v2 (official repository) | Match 117093: actions (`bas/`), ball (`ball/`), calibration (`raw/`: key points, homography, offsets, camera parameters), `README.md` | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), gated with automatic approval, no added condition | CC BY 4.0 | Calibration and accuracy measurement | Citation |
| Dec 4, 2026 | SoccerTrack v2 (mirror) | `videos/118575.mp4`, `videos/128057.mp4`, `videos/132877.mp4` | [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2), public | CC BY 4.0 | Non-regression tests | Citation |
| Dec 4, 2026 | SoccerTrack v2 (official repository) | Key points of matches 118575, 128057, 132877 | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | CC BY 4.0 | Calibration of the non-regression tests | Citation |
| Dec 5, 2026 | SoccerTrack v2 (mirror) | `videos/118576.mp4`, `videos/128058.mp4` | [trackbench/soccertrack_v2](https://huggingface.co/datasets/trackbench/soccertrack_v2), public | CC BY 4.0 | Validation on extracts never used for tuning (phase 4.4) | Citation (CREDITS.md) |
| Dec 5, 2026 | SoccerTrack v2 (official repository) | Key points of matches 118576, 128058 | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | CC BY 4.0 | Calibration of the validation extracts | Citation (CREDITS.md) |
| Dec 7, 2026 | SoccerTrack v2 (official repository): `bas/<match>/..._12_class_events.json` (actions), `mot/<match>.txt` (reference tracking), `ball/<match>_{1st,2nd}_ball.npz` (ball), `raw/<match>/..._player_nodes.csv` and `..._padding_info.csv` (6 matches, 40 MB) | [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) (gated, accepted by the user) | CC BY 4.0 | Alignment of the actions on our clips and criterion A (module A): measurement only, nothing in the product | Citation |
| Dec 7, 2026 | TeamTrack, one football clip, fisheye side: `soccer_side/train/F_20200220_1_0060_0090` (`gt.txt` 0.56 MB, `img1.mp4` 14.5 MB, `seqinfo.ini`) | [Kaggle atomscott/teamtrack](https://www.kaggle.com/datasets/atomscott/teamtrack) | MIT (Kaggle page); website CC BY-SA 4.0: **to clarify** | Check that the ball is annotated (yes, track 22): measurement only, nothing in the product nor in a model | Citation |
| Dec 8, 2026 | TeamTrack, football clips `soccer_side/train` (attached to a Kaggle notebook, not downloaded to the Mac) | Kaggle `atomscott/teamtrack` | MIT (Kaggle page); website CC BY-SA 4.0: **to clarify** | Training attempt of a ball detector (research); the weights obtained (134 MB) are not distributed and do not go into the product until the license of the data is clarified | Citation (CREDITS.md) |

The SHA-256 hashes of the test files are in [tests/regression/donnees.json](../tests/regression/donnees.json).

### Data sent to external services

| Date | What | Where | Visibility | License and obligations |
|---|---|---|---|---|
| Dec 4, 2026 | Detector test bench: 50 JPEG images extracted from 5 SoccerTrack v2 extracts, their annotated boxes, the calibration of 4 matches, and our detection code (`src/scorefoot`, `configs`) | Kaggle, dataset `score-foot-banc-detecteurs` | **Private** (project account) | SoccerTrack v2: CC BY 4.0, redistribution allowed; citation and mention of the modifications in the dataset description. Our code: private at the time |
| Dec 5, 2026 | Campaigns (see `docs/13-kaggle.md`): repository code (sent as the private dataset `score-foot-code`; an earlier variant cloned it from GitHub with a read-only token stored in Kaggle secrets, since abandoned), calibration of 4 matches (dataset `score-foot-points-cles`). The public videos and annotations are downloaded by Kaggle itself from Hugging Face (notebook `score-foot-donnees`) | Kaggle | **Private** | SoccerTrack v2: CC BY 4.0, citation in the dataset description |

Never customers' videos on Kaggle or on any non-European third-party service.

### Pretrained models

| Date | Model | Source | License | Use | Status |
|---|---|---|---|---|---|
| Dec 3, 2026 | `yolo11s.pt`, `yolo11m.pt` (pretrained on COCO) | Ultralytics (automatic download) | AGPL-3.0 | Research reference: player detection | ⚠️ To replace before any commercial use |
| Dec 4, 2026 | `rf-detr-medium.pth` (405 MB, SHA-256 `749ff607…`), pretrained on COCO | Roboflow, automatic download by `rfdetr` in `~/.cache/roboflow/models/` | Apache 2.0 (Medium size) | Phase 3: product detector (chosen candidate) | ✅ |
| Dec 4, 2026 | `rf-detr-large-2026.pth` (136 MB, SHA-256 `0f4e20e1…`), pretrained on COCO | Roboflow, same | Apache 2.0 (Large size) | Phase 3: comparison | ✅ Not chosen (no better than Medium) |
| Dec 5, 2026 | `yolo11x.pt` (115 MB, SHA-256 `7bc158aa…`), pretrained on COCO | Ultralytics (GitHub) | AGPL-3.0 | **Internal quality control only** ([12-yolo-quality-control.md](12-yolo-quality-control.md)): flags disagreements, never a source of labels | ⚠️ Outside the product |
| Dec 7, 2026 | `facebook/dinov2-small` (Hugging Face), appearance embeddings | Meta (Hugging Face) | Apache 2.0 | Local feasibility attempt of Re-ID on 128058:120: measurement only, nothing in the product | ✅ |
| Dec 7, 2026 | ResNet18 architecture (`torchvision`, BSD) **trained from scratch by us** on SoccerTrack v2 (3 matches), no pretrained weights | Us | Our weights (data CC BY 4.0) | Re-ID feasibility attempt: measurement only, weights not distributed | ✅ |
| Dec 8, 2026 | RF-DETR Medium (COCO weights, Apache 2.0) fine-tuned on TeamTrack, on a Kaggle T4 GPU; installation of `rfdetr[train]==1.13.0` (pytorch-lightning, torchmetrics, pycocotools, peft, accelerate...: permissive licenses to confirm package by package), only in `.venv-entrainement` and on Kaggle, never in the product environment | Kaggle `atomscott/teamtrack` | Data MIT (Kaggle page); website CC BY-SA 4.0: **to clarify** | Research attempt; the resulting weights are not distributed and are not in the product | ⚠️ Outside the product until the data license is clarified |

### Installed libraries

Since December 4, 2026: Python 3.12, dependencies pinned in [pyproject.toml](../pyproject.toml).

| Library | Version | License | Status |
|---|---|---|---|
| `ultralytics` | 8.4.226 | AGPL-3.0 | ⚠️ Research only, to replace |
| `torch` / `torchvision` | 2.8.0 / 0.23.0 | BSD | ✅ |
| `rfdetr` | 1.13.0 | Apache 2.0 | ✅ Product detector (added on December 4, 2026) |
| `pydantic`, `pillow`, `requests`, `pyDeprecate` (dependencies of `rfdetr`) | 2.14.4, 13.0.0, 2.34.2, 0.9.0 | MIT, MIT-CMU, Apache 2.0, Apache 2.0 | ✅ |
| `tqdm` (dependency of `rfdetr` and `ultralytics`) | 4.70.1 | MPL-2.0 and MIT | ✅ Used without modification: no obligation |
| `supervision` | 0.29.1 | MIT | ✅ |
| `trackers` | 2.6.0 | Apache 2.0 | ✅ Trackers ByteTrack, OC-SORT, BoT-SORT, C-BIoU, SORT (added on December 4, 2026) |
| `opencv-python` | 4.11.0.86 | Apache 2.0 | ✅ |
| `imageio-ffmpeg` (ffmpeg binary included) | 0.6.0 | BSD-2-Clause (ffmpeg binary: probably GPL) | ✅ On our servers |
| `numpy`, `pandas`, `scipy` | 2.3.5, 2.3.3, 1.16.3 | BSD-3-Clause | ✅ |
| `pyarrow` | 21.0.0 | Apache 2.0 | ✅ |
| `huggingface_hub` | 1.8.0 | Apache 2.0 | ✅ Download tool |
| `kaggle` (+ `six`) | 2.2.5 (+ 1.17.0) | Apache 2.0 (+ MIT) | ✅ Development tool: Kaggle notebooks and GPU (added on December 4, 2026) |
| GitHub MCP server (`api.githubcopilot.com/mcp`, github/github-mcp-server) | remote service | MIT (server code) | ✅ Development tool: read-only access to the repository and Actions, personal token outside the repository (added on December 5, 2026) |
| `SoccerNet` | 0.2.0 | MIT (the code; the data is under NDA) | Removed on December 4, 2026 (unused), no data downloaded |
| `pytest`, `ruff` | 9.2.0, 0.17.6 | MIT | ✅ Development tools (added on December 4, 2026) |

### Resources studied but not used

DFL Bundesliga Data Shootout, Alfheim, SoccerNet (data), Roboflow Universe datasets: no file downloaded.

## Rule for any new dependency

Before adding a library, a model or a dataset:
1. read its license (code **and** weights **and** training data of the weights);
2. add it to this register;
3. refuse AGPL, GPL linked to Python code, "non-commercial", "research only", NDA.

## Sources

- [Ultralytics: licenses](https://www.ultralytics.com/license) and [Is YOLO free for commercial use?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use)
- [Roboflow: RF-DETR model licenses](https://roboflow.com/model-licenses/rf-detr) and [RF-DETR is free to use commercially](https://blog.roboflow.com/rf-detr-is-free-to-use-commercially/)
- [DEIM (Apache 2.0)](https://github.com/Intellindust-AI-Lab/DEIM)
- [Roboflow Trackers (Apache 2.0)](https://trackers.roboflow.com/latest/)
- [BoxMOT (AGPL-3.0)](https://ossinsight.io/analyze/mikel-brostrom/boxmot)
- [SAHI (MIT)](https://github.com/obss/sahi)
- [PARSeq](https://github.com/baudm/parseq)
- [FFmpeg: license and legal aspects](https://www.ffmpeg.org/legal.html)
- [PnLCalib (paper)](https://arxiv.org/abs/2404.08401)

## Appearance Re-ID: candidates (December 7, 2026, not integrated)

Need: separate teammates who cross in a dense group (128058:120, swaps of 10 to 15 s). Nothing below is in the product; everything is to verify before use. (The research outcome is in [14-research-and-results.md](14-research-and-results.md): Re-ID was tried and discarded for version 1.)

| Option | Code | Weights | Verdict |
|---|---|---|---|
| `trackers` BoT-SORT + Re-ID (`reid`) with an OSNet encoder | Apache 2.0 (announced by the `trackers` changelog) | `imagenet` (torchreid) or `sportsmot` (OSNet tuned on SportsMOT, via Deep-EIoU): license of the weights and of SportsMOT **not verified** | Best integration (already our tracking library). Weights to clarify before the product |
| OSNet of `torchreid`, model-zoo weights (MSMT17, Market1501, CUHK03) | MIT | MIT announced, but trained on datasets with research terms | ❌ Not for the product. Acceptable as a **local measuring instrument** only |
| OSNet (MIT code) **retrained by us** on SoccerTrack v2 | MIT | Ours | ✅ Clean license (CC BY 4.0, citation required). Cost: GPU training on Kaggle; uncertainty: separating identical jerseys at ~50 px tall |
| Generic embeddings DINOv2 or SigLIP | Apache 2.0 | Apache 2.0 | ✅ Clean license, no training: good quick feasibility test |
| DINOv3 | Custom Meta license | Same | ⚠️ Commercial use allowed but with conditions (redistribution, prohibited uses): legal review before any use |

Sources: [`trackers` changelog](https://trackers.roboflow.com/develop/changelog/), [OSNet weights for `trackers`](https://huggingface.co/CondadosAI/osnet-trackers/blob/main/README.md), [SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/), [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license).
