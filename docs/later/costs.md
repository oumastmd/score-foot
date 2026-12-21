# Cost estimate

Estimates to be confirmed on real matches.

## Vision computing (GPU)

| Option | Cost per 90-minute match |
|---|---|
| Cloud GPU (for example a T4 or an L4) | about €1 to €3 |
| Local GPU (RTX 3060/4060, one-time purchase of €300 to €500) | almost free afterwards |
| Apple Silicon Mac (MPS) | enough to develop and test, too slow for production |

## Verification LLM (cascade)

Assumptions:
- about 800 actions per match;
- 6 images of 640×360 per verified clip, i.e. about 2,500 input tokens;
- a short JSON answer.

Claude API prices (cached on November 3, 2026, to re-check):
- Claude Haiku 5.5: $0.10 per million input tokens and $0.50 for output, for prompts up to 100,000 tokens;
- Claude Opus 5.5: $4 for input and $20 for output.

| Step | Clips concerned | Cost per clip | Cost per match |
|---|---|---|---|
| Claude Haiku 5.5 | about 150 (20%) | about $0.0005 | about $0.08 |
| Claude Opus 5.5, low effort | about 30 (4%) | about $0.02 | about $0.60 |
| **LLM total** | | | **less than $1 per match** |

With the Batch API (50% cheaper): about $0.35 per match.

## Total

**About €2 to €4 per match**, GPU included. The vision computing costs more than the LLM.

## The most important lever

A **fixed camera** that films the whole pitch gains more accuracy than any LLM. TV video is the hardest and most expensive case.
