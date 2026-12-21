# Cross quality control with YOLO (internal tool)

Decision of December 5, 2026. **The product stays 100% RF-DETR + C-BIoU (Apache 2.0).** YOLO is neither fine-tuned nor integrated into the product. The largest available version (YOLO11x) is only used as an **internal quality-control tool**: a second opinion that points out where to look.

## Rules (non-negotiable)

1. **YOLO flags, it produces nothing.** Its detections are only used to spot **disagreements** between our model, YOLO and the human annotations. They are **never** copied into our annotations, our training data or our models.
2. **The correction comes from a human or from the original annotations.** Each alert is checked by eye (video, thumbnail sheet). A correction is entered by hand in a corrections file, with the person and the date, never filled in automatically from YOLO.
3. **No training on YOLO outputs** (no pseudo-labels, no distillation). The only effect of YOLO on training is indirect: it helps to **choose** which images (already annotated by humans) deserve to be reviewed or added first.
4. **Internal use, on our machines** (Mac, private Kaggle notebooks). Never in a service reachable by customers, never distributed.
5. **Code separation**: the tool lives in `scripts/qualite/`, outside the `scorefoot` package. Its outputs go to `data/qualite/` (not versioned). The product package never imports this code.
6. **Traceability**: every run is noted in the log of resources ([09-licenses.md](09-licenses.md)), with the weights used.

## Why these rules

- **AGPL-3.0**: the license allows private use; its obligations (publishing the code) apply when the software is **distributed** or made to be used **remotely** by others (rules 4 and 5).
- **Ultralytics' position**: it considers that models trained with its code, or fine-tuned from its weights, are covered by the AGPL, and it asks for an Enterprise license even for some internal tools. Using YOLO outputs as training labels would be a gray area: hence rules 1 to 3, which keep YOLO **outside** everything that ends up in the product.
- This is not legal advice: have it validated by a lawyer before the commercial launch, like the rest of the license register.

## What the tool flags

On annotated images (SoccerTrack v2), keeping only the people on the pitch:

| Alert | Meaning | Use |
|---|---|---|
| **A. Blind spot of our model** | Annotated player, found by YOLO, missed by RF-DETR | Images to add first to the training (with their **human** annotations) |
| **B. Missed by both** | Annotated player, found by no detector | Hard case (hidden, blurred) or annotation to check |
| **C. Seen by both, absent from the annotations** | Person detected by RF-DETR and by YOLO, without annotation | Often a referee (not annotated in `boxes.parquet`), otherwise a missing annotation to check |
| **D. Isolated detection of our model** | Seen only by RF-DETR, with no annotation nor YOLO agreement | Probable false detection of our model |

Outputs: a table of alerts (CSV), thumbnail sheets per alert type for human review, a numerical summary, and an empty corrections file to fill in by hand.
