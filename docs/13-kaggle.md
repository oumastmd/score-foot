# Running campaigns on Kaggle or locally

A **campaign** is a series of project steps: `tests`, `donnees` (data), `reference` (full non-regression), `banc` (detector bench), `trackers` (full pipeline detectors × trackers), `qualite` (YOLO11x quality control, see [12-yolo-quality-control.md](12-yolo-quality-control.md)), `ballon` (training of a ball detector, 35 min on a T4; attaches the public dataset `atomscott/teamtrack` and installs `rfdetr[train]` on Kaggle; the Mac can do it with `.venv-entrainement`, never in `.venv`). The steps are defined once in [src/scorefoot/campagne/etapes.py](../src/scorefoot/campagne/etapes.py) and run by the same executor ([executeur.py](../src/scorefoot/campagne/executeur.py)) on the Mac and on Kaggle. Only the device (`mps` or `cuda`) and the place where the code and the data are located change.

## When to use what

| Situation | Command |
|---|---|
| Quick check (a few minutes, 1 extract) | `.venv/bin/scorefoot campagne --ou local --rapide` |
| One specific step locally | `.venv/bin/scorefoot campagne --ou local --etapes reference` |
| Long processing, Kaggle quota available | `.venv/bin/scorefoot campagne --ou kaggle --etapes banc trackers` |
| Kaggle with code not yet pushed | add `--source dataset` |
| Follow then retrieve | `.venv/bin/scorefoot campagne etat`, then `.venv/bin/scorefoot campagne recuperer` |
| Everything at once (launch, wait, retrieve) | add `--attendre` |

The results arrive in `data/campagnes/<date>-<local|kaggle>[-rapide]/`: `journal.json` (duration and return code of each step), `log_<step>.txt`, the light results (JSON comparisons, quality-control alerts and sheets) and, for Kaggle, `source.json` (repository, exact commit, date) and `lancement.json`. Kaggle quota: 30 GPU hours per week; the full campaign takes about 3 to 4 h.

## What happens on Kaggle

**Standard method of the project (decision of December 5, 2026, to keep)**: everything goes through the `kaggle` command-line tool, and **Kaggle never accesses GitHub**: the Mac sends the code into a private dataset. No GitHub token or Kaggle secret is needed; do not reintroduce cloning.

| Private element | Versioned template | Role |
|---|---|---|
| Dataset `score-foot-code` | (sent at every launch) | The code. `code/SOURCE.json` says where it comes from: repository, commit, clean tree or not. |
| Dataset `score-foot-points-cles` | (sent by `scorefoot campagne preparer`) | The gated calibration files (Kaggle has no Hugging Face account). |
| Notebook `score-foot-donnees` (no GPU) | [kaggle/donnees.py](../kaggle/donnees.py) | Downloads the public videos and annotations of SoccerTrack v2 (CC BY 4.0) from Hugging Face, checking their hashes. Its output is the input of the campaigns: the videos never go through the Mac. |
| Notebook `score-foot-campagne-gpu` (GPU T4 x2) | [kaggle/campagne.py](../kaggle/campagne.py) | Copies the code, installs [kaggle/requirements-kaggle.txt](../kaggle/requirements-kaggle.txt) (same versions as [pyproject.toml](../pyproject.toml), checked by a test) and the package, plugs in the data, runs the executor, writes the results into `/kaggle/working/resultats/`. |

**Source of the code.** By default (`--source github`), the launcher sends a `git archive` of the current commit: it refuses to start if files are modified or if the commit is not pushed to GitHub. The campaign therefore corresponds exactly to a commit of the repository. `--source dataset` sends the working copy as it is (tests before commit); `SOURCE.json` flags it (`arbre_propre: false`).

**GPU.** Kaggle's only GPU is the T4 x2 (`--accelerateur NvidiaTeslaT4`, the default). The P100 is withdrawn: if requested, it runs on a T4. The TPU (`TpuV5E8`) is of no use to this project: RF-DETR, YOLO and the trackers are written in PyTorch for CUDA. Kaggle accepts **at most 2 GPU sessions at a time**, and a session can wait in a queue when the T4s are saturated (from a few minutes to more than 10 hours observed).

**Why not the MCP server or the secrets (observed on December 5, 2026).** A notebook launched by `kaggle kernels push` cannot read the Kaggle secrets (`ConnectionError`); a notebook launched by the MCP server reads them, but its input data is not attached. Sending the code as a dataset avoids both problems.

**Downloading results.** `kaggle kernels output` can be interrupted by the server on large files (connection reset); the download resumes where it stopped, so run it again until the file is complete.

## To do once by the user

1. **Prepare Kaggle** (after commit and push): `.venv/bin/scorefoot campagne preparer --ou kaggle`. To redo when the test data changes.
2. After a Mac restart: `launchctl setenv KAGGLE_API_TOKEN "$(cat ~/.kaggle/access_token)"` (and `GITHUB_MCP_TOKEN` below), then reopen Claude.

The GitHub token and the Kaggle secret `GITHUB_TOKEN` created on December 5, 2026 are no longer used: they can be deleted (GitHub: https://github.com/settings/personal-access-tokens; Kaggle: *Add-ons > Secrets* in a notebook).

## GitHub MCP server (for Claude)

It allows Claude to read the repository, the commits and the Actions from the conversation, for example to check that the commit launched on Kaggle is on GitHub. It is declared in [.mcp.json](../.mcp.json) as **read-only** (`X-MCP-Readonly: true`, tools `context`, `repos`, `actions`). Commits and pushes keep going through `git`, only at the user's request.

1. Create a **second** fine-grained token (https://github.com/settings/personal-access-tokens/new), limited to this repository, read-only: *Contents*, *Metadata*, *Actions*, *Pull requests*, *Issues*.
2. Store it outside the repository, without it appearing in the terminal history:
   ```bash
   mkdir -p ~/.github && read -s "?GitHub MCP token: " T && printf '%s' "$T" > ~/.github/mcp_token && chmod 600 ~/.github/mcp_token && unset T
   ```
3. Pass it to the Claude application (to redo after every Mac restart), then quit and reopen Claude:
   ```bash
   launchctl setenv GITHUB_MCP_TOKEN "$(cat ~/.github/mcp_token)"
   ```
4. In Claude, approve the `github` server when opening the project.

## Rules

- **Public test data** only (SoccerTrack v2, CC BY 4.0; TeamTrack for the ball attempt): never a customer video on Kaggle or on any non-European third-party service.
- No token in the files sent: the Kaggle token stays in `~/.kaggle/access_token`; a test checks that the notebooks use neither a secret nor GitHub access.
- Light results only in `/kaggle/working/resultats/`: no video, no model weights beyond the one model of the `ballon` step (the repository is copied into `/tmp/score-foot`, outside the output).
- Notebooks and datasets stay **private**.
