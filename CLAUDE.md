# score-foot

This file is read automatically by Claude Code at the start of every conversation opened in this folder. It allows resuming the project without the history of the original conversation (December 3, 2026).

## Language and communication

- Documentation, code comments in new code and commit messages are written in **English**. The code base itself (module, function and setting names, docstrings) is still in French, because the project started in French; keep that naming when editing existing code.
- Assistants answer the user **in French, concisely**.
- score-foot is a **standalone** project: do not mix its files, tickets or context with any other project.

## The project in one sentence

From the video of a football match (tactical camera, then TV), automatically produce, on the same player tracking:
- **module A, per-player clips**: one clip for each of their actions, from a few seconds before the reception of the ball to the pass, the shot or the loss of the ball;
- **module B, tactical analysis**: minimap, formation, block, pressing, physical data and match report.

**Version 1 is a local tool** (Python package `scorefoot`), without SaaS. Its features and the work order are in [docs/00-version-1.md](docs/00-version-1.md): every new task must match it.

## Where to find what

| File | Content |
|---|---|
| [docs/00-version-1.md](docs/00-version-1.md) | **Version 1 features, status, success criteria, work order** |
| [docs/14-research-and-results.md](docs/14-research-and-results.md) | **The research carried out: tests, figures, choices and reasons, discarded attempts** |
| [docs/01-product-idea.md](docs/01-product-idea.md) | Idea of the two modules, targets, competitors, pricing model |
| [docs/02-technical-architecture.md](docs/02-technical-architecture.md) | Vision pipeline, cascade verification, diagram, stack |
| [docs/later/costs.md](docs/later/costs.md) | SaaS version (outside version 1): cost per match (GPU, LLM) |
| [docs/later/legal.md](docs/later/legal.md) | SaaS version (outside version 1): rights on videos, GDPR, terms of service |
| [docs/05-data-resources.md](docs/05-data-resources.md) | Test video datasets, links, access procedure |
| [docs/06-status-and-next-steps.md](docs/06-status-and-next-steps.md) | **What is done, what waits for the user, what comes next** |
| [docs/08-code-architecture.md](docs/08-code-architecture.md) | **Target code architecture**: package, data contracts, reliable tracking, test strategy |
| [docs/09-licenses.md](docs/09-licenses.md) | **License register**: what is allowed in a commercial product |
| [docs/10-refactoring-plan.md](docs/10-refactoring-plan.md) | **Phased refactoring plan**, with end criteria |
| [docs/11-gpu-cloud.md](docs/11-gpu-cloud.md) | Comparison of cloud GPUs (prices, offers) for training |
| [docs/12-yolo-quality-control.md](docs/12-yolo-quality-control.md) | **Rules for using YOLO**: internal quality-control tool, never in the product nor in the data |
| [docs/07-test-video-analysis.md](docs/07-test-video-analysis.md) | Analysis of the SoccerTrack v2 video, detector, tracker and team measurements |
| [docs/13-kaggle.md](docs/13-kaggle.md) | **Campaigns on Kaggle or locally**: commands, notebooks, GPU, steps to do once |
| [configs/defaut.toml](configs/defaut.toml) | **All thresholds** of the pipeline, with unit and justification. No magic number in the code |
| [src/scorefoot/](src/scorefoot/) | The package: `geometrie`, `detection`, `suivi`, `equipes`, `evaluation`, `etapes`, `visu`, `config`, `schemas`, `manifest`, `regression`, `donnees`, `actions` (annotated actions aligned on our clips), `clips` (module A: windows, ffmpeg montage, mapping), `ballon` (ball), `campagne`, `cli` |
| [src/scorefoot/cli.py](src/scorefoot/cli.py) | Single command `scorefoot`: `suivi`, `equipes`, `correction`, `pipeline`, `clips`, `regression`, `campagne`, `telecharger` |
| [tests/regression/](tests/regression/) | Test data (`donnees.json`, hashes) and the **non-regression reference** (`reference.json`) |
| [src/scorefoot/campagne/](src/scorefoot/campagne/) | Campaigns: common steps, identical executor on the Mac and on Kaggle, `local` and `kaggle` launchers |
| [kaggle/](kaggle/) | Kaggle notebook templates (`donnees.py`, `campagne.py`; the code arrives through a private dataset, Kaggle never accesses GitHub) and `requirements-kaggle.txt` |
| [scripts/](scripts/) | Research: one script per experiment, outside the package |
| [README.md](README.md) | Presentation of the GitHub repository, installation, usage |

## Folder organization (not versioned)

| Folder | Content |
|---|---|
| `data/raw/soccertrack_v2/` | Clips and tracking annotations (mirror `trackbench/soccertrack_v2`) |
| `data/raw/soccertrack_v2_officiel/` | Actions, ball, reference tracking and calibration (gated official repository `atomscott/soccertrack-v2`) |
| `data/raw/teamtrack/` | One TeamTrack clip (ball-detector attempt) |
| `data/output/` | Results: analysis images, annotated videos, trajectories, `validation/` and `validation_variantes/` (one folder per extract) |
| `data/campagnes/` | Results of the campaigns (local and Kaggle) |
| `models/` | YOLO weights downloaded automatically, path set in `configs/defaut.toml` |

## Git repository

- GitHub repository: see the [README](README.md), branch `main`.
- We version the code, the configuration, the documentation, `pyproject.toml` and `tests/`. **We never version** `data/`, `models/`, `.venv/` nor `.claude/settings.local.json` (see [.gitignore](.gitignore)).
- Only commit or push when the user asks.

**At the start of a new conversation, first read `docs/00-version-1.md` then `docs/06-status-and-next-steps.md`**, then update it at the end of each important step.

## Decisions already made (do not question without reason)

1. The core of the system is a **computer-vision pipeline** (detector, tracker, team color, number OCR, Re-ID), not an LLM agent.
2. The orchestration is a **deterministic pipeline** (Python + task queue), not an agent that "decides".
3. *(SaaS version, outside version 1.)* Human validation is replaced by a **three-level verification**: consistency rules, then cross-check between models, then a cascade of vision LLMs (Claude Haiku 5.5, then Claude Opus 5.5) **only on doubtful clips**.
4. The platform **publishes nothing and keeps nothing**: temporary storage during the processing, clips given only to the user who uploaded the video, automatic deletion.
5. **No retraining on customers' videos.** Models improve with our own reference videos.
6. Starting target: **amateur and academy videos with a tactical camera**. TV videos will come later.
7. **Running on Kaggle (standard method, December 5, 2026)**: the Mac sends the code into the private dataset `score-foot-code` (`git archive` of the pushed commit, clean tree required; `--source dataset` for a working copy), with `code/SOURCE.json` (repository, commit, clean tree). Launch with the `kaggle` command-line tool through `scorefoot campagne --ou kaggle`. **Never a GitHub clone nor a `GITHUB_TOKEN` secret on Kaggle**, and no notebook launch through the MCP server (it does not attach the data). Details: [docs/13-kaggle.md](docs/13-kaggle.md).

## Technical environment

- Apple Silicon Mac (arm64): PyTorch can use the GPU through MPS.
- **Python 3.12** (Homebrew: `/opt/homebrew/bin/python3.12`). Project environment: `.venv/`, created with `python3.12 -m venv .venv` then `.venv/bin/pip install -e ".[detection,recherche,dev]"`. Commands: `.venv/bin/scorefoot`, `.venv/bin/hf`, `.venv/bin/pytest`, `.venv/bin/ruff`. Training of the ball detector needs extra packages (`rfdetr[train]`) that go in a separate environment (`.venv-entrainement`), never in `.venv`.
  - Pinned dependencies in [pyproject.toml](pyproject.toml). The core (`numpy`, `pandas`, `scipy`, `opencv-python`, `supervision`, `pyarrow`, `imageio-ffmpeg`) only has permissive licenses. The `recherche` option adds `ultralytics` (AGPL) and `torch`; the `dev` option adds `pytest`, `ruff` and `huggingface_hub`.
  - Move from Python 3.9 to 3.12 on December 4, 2026, with results identical to the byte on the 5 reference extracts.
- **ffmpeg**: there is no system ffmpeg. The binary supplied by `imageio-ffmpeg` (ffmpeg 7.1) is used; its path is obtained with `imageio_ffmpeg.get_ffmpeg_exe()`.
- **Kaggle MCP server** (`https://www.kaggle.com/mcp`): declared in [.mcp.json](.mcp.json), OAuth 2.0 connection by the user with `/mcp`. Used to consult Kaggle (GPU quota, notebook status, search); notebooks are launched with the `kaggle` tool (decision 7). Only GPU: T4 x2 (the P100 is withdrawn by Kaggle, the TPU cannot be used by a PyTorch CUDA pipeline), at most 2 GPU sessions. Authentication by token (OAuth does not pass the account): the token is stored by the user in `~/.kaggle/access_token` (permissions 600, outside the repository), read by the `kaggle` tool; `.mcp.json` sends it with `${KAGGLE_API_TOKEN:-}`. The Claude application does not read `~/.zshrc`: the variable is passed to it with `launchctl setenv KAGGLE_API_TOKEN "$(cat ~/.kaggle/access_token)"`, **to rerun after every restart of the Mac**, then quit and reopen Claude. Quota: 30 GPU hours and 20 TPU hours per week. **The token is never written in a file of the repository nor in the conversation.** Command-line tool: `.venv/bin/kaggle`.
- **GitHub MCP server** (`https://api.githubcopilot.com/mcp/`): declared in [.mcp.json](.mcp.json) as **read-only** (`X-MCP-Readonly`, tools `context`, `repos`, `actions`). Personal fine-grained token stored by the user in `~/.github/mcp_token` (permissions 600, outside the repository), passed to the application by `launchctl setenv GITHUB_MCP_TOKEN "$(cat ~/.github/mcp_token)"` (**to rerun after every restart of the Mac**, then reopen Claude). Procedure: [docs/13-kaggle.md](docs/13-kaggle.md).
- **Hugging Face MCP server**: declared in [.mcp.json](.mcp.json). At the first opening, Claude Code asks to approve it, then authentication is needed with `/mcp`. It is used to **search** datasets; the **download** of the test data is done with `.venv/bin/scorefoot telecharger`.

## Working rules

- **Licenses**: no AGPL, code-linked GPL, "non-commercial" or "research only" dependency in the product. **Ultralytics YOLO is AGPL-3.0**: local research only, to replace (RF-DETR, Apache 2.0). Every new library, model or dataset is first added to [docs/09-licenses.md](docs/09-licenses.md). **Every resource downloaded or used is noted the same day in the "Log of the resources actually used" of this file**, and any CC BY data is cited in [CREDITS.md](CREDITS.md).
- **YOLO = quality control only**: the product is 100% RF-DETR + C-BIoU (Apache 2.0). YOLO11x is only used to **flag** disagreements for a human review (`scripts/qualite/`); no YOLO output is ever copied into annotations, training data or models. Full rules: [docs/12-yolo-quality-control.md](docs/12-yolo-quality-control.md).
- **Tests**: every pipeline change passes `.venv/bin/pytest` (unit + integration, about 3 s), `.venv/bin/pytest -m regression` (video non-regression, about 1 min, reference `tests/regression/reference.json`) and `.venv/bin/ruff check src tests`. Every new calculation function arrives with its unit tests. A measure that degrades on a single extract blocks the commit. A measure that improves updates `reference.json` in the same commit.
- **Refactoring**: follow [docs/10-refactoring-plan.md](docs/10-refactoring-plan.md) phase by phase. Never mix "moving code" and "changing its behavior" in the same commit.
- **No overfitting**: a threshold is tuned on the reference extracts and validated on extracts never used to tune it.
- Videos go in `data/` (`data/raw/` for sources, `data/output/` for clips). Never version them: they are heavy and subject to license.
- **Never ask for nor display a token** (Hugging Face, Kaggle, Anthropic). The user logs in personally with `hf auth login` or a Kaggle token file.
- **Do not accept a license agreement or an NDA in the user's place.** For SoccerNet, it is the user who accepts the NDA on Hugging Face.
- SoccerNet is limited to **research** by its NDA. Its videos must never be used in the commercial product.
- Before launching a long or costly processing (Claude API calls on many clips), announce the estimated cost.
