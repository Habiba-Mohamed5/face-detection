#!/usr/bin/env python3
"""Face detection with two backends, benchmarked on the same images.

    python detect_faces.py --image demo_output/obama.jpg
    python detect_faces.py --image demo_output/solvay_1911.jpg --backend both --tile
    python detect_faces.py --source 0                 # webcam, press q to quit

Backends
    haar  OpenCV's bundled Viola-Jones cascades (frontal + profile), no download
    dnn   OpenCV's YuNet detector (ONNX, ~230 KB, downloaded once)

YuNet resizes its input, so small faces in a big photo get blurry and vanish.
`--tile` splits the image into overlapping tiles and merges the boxes with
non-maximum suppression, which is the cheap fix for group photos.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

MODEL_DIR = "models"
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
             "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def ensure_dnn() -> str:
    """YuNet, OpenCV's own tiny face detector (~230 KB)."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    model = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(model) or os.path.getsize(model) < 100000:
        print("downloading the YuNet face detector (~230 KB)")
        request = urllib.request.Request(YUNET_URL, headers={"User-Agent": "face-detection-demo/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, open(model, "wb") as fh:
            fh.write(response.read())
    return model


def detect_haar(image, scale_factor: float = 1.1, min_neighbors: int = 5, min_size: int = 30) -> List[Detection]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    detections: List[Detection] = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        faces = cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors,
                                         minSize=(min_size, min_size))
        for x, y, w, h in faces:
            detections.append(Detection(int(x), int(y), int(w), int(h)))
        if name.endswith("profileface.xml"):
            # Profiles are only found facing one way, so run the mirrored image too.
            flipped = cv2.flip(gray, 1)
            faces = cascade.detectMultiScale(flipped, scaleFactor=scale_factor, minNeighbors=min_neighbors,
                                             minSize=(min_size, min_size))
            for x, y, w, h in faces:
                detections.append(Detection(int(gray.shape[1] - x - w), int(y), int(w), int(h)))
    return nms(detections, 0.3)


def _dnn_on(detector, image, confidence: float, offset=(0, 0)) -> List[Detection]:
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    detector.setScoreThreshold(confidence)
    _, faces = detector.detect(image)
    out: List[Detection] = []
    if faces is None:
        return out
    for face in faces:
        x, y, w, h = face[:4]
        out.append(Detection(int(x + offset[0]), int(y + offset[1]), int(w), int(h), float(face[-1])))
    return out


def detect_dnn(image, confidence: float = 0.6, tile: bool = False, grid: Tuple[int, int] = (3, 2)) -> List[Detection]:
    model = ensure_dnn()
    detector = cv2.FaceDetectorYN.create(model, "", (320, 320), confidence, 0.3, 5000)
    if not tile:
        return nms(_dnn_on(detector, image, confidence), 0.3)

    height, width = image.shape[:2]
    columns, rows = grid
    tile_w, tile_h = width // columns, height // rows
    overlap = int(0.15 * min(tile_w, tile_h))
    found: List[Detection] = []
    for row in range(rows):
        for column in range(columns):
            x0 = max(0, column * tile_w - overlap)
            y0 = max(0, row * tile_h - overlap)
            x1 = min(width, (column + 1) * tile_w + overlap)
            y1 = min(height, (row + 1) * tile_h + overlap)
            found.extend(_dnn_on(detector, image[y0:y1, x0:x1], confidence, offset=(x0, y0)))
    return nms(found, 0.3)


def nms(detections: List[Detection], threshold: float = 0.3) -> List[Detection]:
    if not detections:
        return []
    boxes = np.array([[d.x, d.y, d.x + d.w, d.y + d.h] for d in detections], dtype=float)
    scores = np.array([d.score for d in detections], dtype=float)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-9)
        order = order[1:][iou <= threshold]
    return [detections[i] for i in keep]


def annotate(image, detections: List[Detection], label: str = "") -> np.ndarray:
    canvas = image.copy()
    for index, detection in enumerate(detections, start=1):
        x, y, w, h = detection.box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (60, 200, 60), 2)
        cv2.putText(canvas, str(index), (x + 4, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 200, 60), 1)
    if label:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return canvas


def run(image, backend: str, tile: bool, confidence: float) -> Tuple[List[Detection], float]:
    started = time.time()
    if backend == "haar":
        detections = detect_haar(image)
    elif backend == "dnn":
        detections = detect_dnn(image, confidence=confidence, tile=tile)
    else:
        raise SystemExit(f"unknown backend {backend}")
    return detections, (time.time() - started) * 1000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="*", default=[], help="one or more image files")
    ap.add_argument("--dir", default="", help="folder of images")
    ap.add_argument("--source", default="", help="webcam index for a live window")
    ap.add_argument("--backend", default="haar", choices=["haar", "dnn", "both"])
    ap.add_argument("--tile", action="store_true", help="tile the image before the DNN (group photos)")
    ap.add_argument("--confidence", type=float, default=0.6)
    ap.add_argument("--out-dir", default="demo_output")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.source:
        capture = cv2.VideoCapture(int(args.source))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections, ms = run(frame, "haar" if args.backend == "both" else args.backend, args.tile, args.confidence)
            canvas = annotate(frame, detections, f"{len(detections)} faces  {ms:.0f} ms")
            cv2.imshow("face detection - press q", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        capture.release()
        cv2.destroyAllWindows()
        return 0

    paths = []
    if args.image:
        paths.extend(args.image)
    if args.dir:
        paths.extend(sorted(os.path.join(args.dir, name) for name in os.listdir(args.dir)
                            if name.lower().endswith((".jpg", ".jpeg", ".png"))))
    if not paths:
        raise SystemExit("give --image, --dir or --source")

    backends = ["haar", "dnn"] if args.backend == "both" else [args.backend]
    report = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            print(f"skipping {path}")
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        for backend in backends:
            detections, ms = run(image, backend, args.tile, args.confidence)
            label = f"{backend}{' + tiling' if args.tile and backend == 'dnn' else ''}: {len(detections)} faces, {ms:.0f} ms"
            output = os.path.join(args.out_dir, f"{stem}_{backend}{'_tiled' if args.tile and backend == 'dnn' else ''}.png")
            cv2.imwrite(output, annotate(image, detections, label))
            report.append({
                "image": path,
                "backend": backend,
                "tiled": bool(args.tile and backend == "dnn"),
                "faces": len(detections),
                "milliseconds": round(ms, 1),
                "boxes": [{"x": d.x, "y": d.y, "w": d.w, "h": d.h, "score": round(d.score, 3)} for d in detections],
                "output": output,
            })
            print(label, "->", output)

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
