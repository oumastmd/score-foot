"""Compare plusieurs réglages de détection YOLO sur une image de SoccerTrack v2.

Pour chaque réglage, mesure le rappel par rapport aux 22 joueurs annotés,
le nombre de détections en plus (arbitre, staff, public) et le temps de calcul.

Usage (depuis le dossier models/, pour que les poids y soient téléchargés) :
    cd models && ../.venv/bin/python -I ../scripts/test_detection.py \
        ../data/raw/soccertrack_v2/videos/117093.mp4 \
        ../data/raw/soccertrack_v2/annotations/boxes.parquet 117093 3000 \
        ../data/output/analyse_117093
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torchvision
from ultralytics import YOLO

PERSON, BALL = 0, 32  # classes COCO


def charger_gt(parquet, sequence, frame):
    t = pq.read_table(parquet, filters=[("sequence", "=", sequence), ("frame", "=", frame)],
                      columns=["x", "y", "w", "h"])
    xywh = np.stack([t[c].to_numpy() for c in ["x", "y", "w", "h"]], axis=1)
    return np.c_[xywh[:, :2], xywh[:, :2] + xywh[:, 2:]]


def lire_image(video, frame):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        sys.exit("Impossible de lire l'image %d" % frame)
    return img


def detecter(model, img, imgsz):
    r = model.predict(img, imgsz=imgsz, conf=0.25, classes=[PERSON, BALL],
                      device="mps", verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()


def detecter_tuiles(model, img, tuile=1280, chevauchement=256):
    H, W = img.shape[:2]
    pas = tuile - chevauchement
    xs = list(range(0, max(W - tuile, 0) + 1, pas))
    if xs[-1] + tuile < W:
        xs.append(W - tuile)
    B, C, K = [], [], []
    for x0 in xs:
        b, c, k = detecter(model, img[:, x0:x0 + tuile], tuile)
        b[:, [0, 2]] += x0
        B.append(b); C.append(c); K.append(k)
    B, C, K = np.concatenate(B), np.concatenate(C), np.concatenate(K)
    garde = torchvision.ops.batched_nms(torch.tensor(B), torch.tensor(C), torch.tensor(K), 0.5).numpy()
    return B[garde], C[garde], K[garde], len(xs)


def rappel(gt, det, seuil):
    if len(det) == 0:
        return 0
    iou = torchvision.ops.box_iou(torch.tensor(gt), torch.tensor(det)).numpy()
    trouves, utilises = 0, set()
    for i in np.argsort(-iou.max(axis=1)):
        j = int(np.argmax(np.where([k in utilises for k in range(iou.shape[1])], -1, iou[i])))
        if iou[i, j] >= seuil:
            trouves += 1
            utilises.add(j)
    return trouves


def dessiner(img, gt, B, K, chemin):
    out = img.copy()
    for x1, y1, x2, y2 in gt.astype(int):
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for (x1, y1, x2, y2), k in zip(B.astype(int), K):
        couleur = (0, 0, 255) if k == PERSON else (0, 255, 255)
        cv2.rectangle(out, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), couleur, 2)
    cv2.imwrite(str(chemin), out)


def main():
    video, parquet, sequence, frame, sortie = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5])
    img = lire_image(video, frame)
    gt = charger_gt(parquet, sequence, frame)
    print("Image %d : %dx%d, %d joueurs annotés" % (frame, img.shape[1], img.shape[0], len(gt)))
    print("%-34s %8s %8s %8s %7s %8s" % ("réglage", "rappel50", "rappel30", "pers.", "ballons", "temps"))
    for nom_modele in ["yolo11s.pt", "yolo11m.pt"]:
        model = YOLO(nom_modele)
        detecter(model, img[:640, :640], 640)  # préchauffage du GPU
        essais = [("plein cadre imgsz=640", lambda: detecter(model, img, 640) + (1,)),
                  ("plein cadre imgsz=1920", lambda: detecter(model, img, 1920) + (1,)),
                  ("plein cadre imgsz=4096", lambda: detecter(model, img, 4096) + (1,)),
                  ("tuiles 1280 (pleine résolution)", lambda: detecter_tuiles(model, img))]
        for nom, f in essais:
            t0 = time.time()
            B, C, K, n = f()
            dt = time.time() - t0
            pers = B[K == PERSON]
            print("%-34s %5d/%d %5d/%d %8d %7d %7.2fs" % (
                nom_modele[:-3] + " " + nom, rappel(gt, pers, 0.5), len(gt), rappel(gt, pers, 0.3), len(gt),
                len(pers), int((K == BALL).sum()), dt))
            if nom.startswith("tuiles"):
                dessiner(img, gt, B, K, sortie / ("detection_%s_tuiles.jpg" % nom_modele[:-3]))


if __name__ == "__main__":
    main()
