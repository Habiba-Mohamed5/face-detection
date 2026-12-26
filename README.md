# Face Detection

Two face detectors, benchmarked on the same photos, with the failure cases kept
in the repo instead of hidden.

![solvay](demo_output/solvay_1911_dnn_tiled.png)

The 1911 Solvay conference photo: 29 physicists, 22 faces found in 120 ms by
YuNet with tiling. The seven misses are faces turned away, in shadow, or
partly behind another person - visible in the image above.

## Results

Measured by `detect_faces.py` on this machine (CPU), images resized to 1400 px:

| Image | Haar (frontal + profile) | YuNet (OpenCV ONNX) |
| --- | --- | --- |
| Obama official portrait | 3 boxes: 1 face + 2 false positives, 2612 ms | 1 face, 117 ms |
| Biden official portrait | 1 face, 1675 ms | 1 face, 99 ms |
| Solvay 1911 group photo (29 people) | 20 faces, 2608 ms | 22 faces, 120 ms |

The Obama row is the useful one: Haar's cascade fires on the necktie and on the
background pattern, and takes 2.6 seconds to do it. YuNet is about 20x faster
and does not produce those false positives.

![obama haar](demo_output/obama_haar.png)

## Run it

```bash
pip install -r requirements.txt

# one image, both backends
python detect_faces.py --image demo_output/obama.jpg --backend both

# a group photo, with tiling for small faces
python detect_faces.py --image demo_output/solvay_1911.jpg --backend dnn --tile

# a whole folder, writing annotated copies and a JSON report
python detect_faces.py --dir my_photos --backend dnn --json out.json

# live webcam window
python detect_faces.py --source 0 --backend dnn
```

Backends:

- **haar** - OpenCV's bundled Viola-Jones cascades (frontal + mirrored profile).
  No download, works offline, fast to set up, but it produces false positives
  and misses anything that is not a near-frontal face.
- **dnn** - OpenCV's YuNet (ONNX, ~230 KB, downloaded on first use) through
  `cv2.FaceDetectorYN`. Handles angles and small faces much better.

`--tile` splits the image into a 3x2 grid with 15% overlap, runs the detector on
each tile and merges the boxes with non-maximum suppression. It is the cheap fix
for group photos, where resizing a 1400 px image down to the detector's input
size would erase every face.

### On a phone (Google Colab)

`colab/Face_Detection.ipynb` installs OpenCV, downloads the model, runs both
backends on the included images, and lets you upload a photo of your own.

## How it works

```
detect_faces.py
  detect_haar()    equalise the grey image, run the frontal and profile cascades,
                   mirror the image for the other profile direction
  detect_dnn()     YuNet on the whole image, or on overlapping tiles
  nms()            merge overlapping boxes (intersection over union > 0.3)
  annotate()       draw boxes and a caption with the count and the time
```

Everything is deterministic and CPU-only: no GPU, no cloud service, no face
recognition. This detects *where* faces are, not *who* they are.

## What this does not do

- **No identity, no recognition, no embedding.** There is no face-matching code
  here and no model that could tell two people apart.
- **No landmarks or alignment.** Boxes only.
- **No tracking between frames.** On a video the boxes are recomputed per frame,
  so they jitter; a tracker would be the next step.
- **Small faces still fail.** In the Solvay photo, faces under about 20 px are
  missed even with tiling; a dedicated small-face model or higher input
  resolution would be needed.
- **No face quality checks.** Blurred, occluded and side-profile faces are
  reported the same way as clear ones when they are found at all.

## Images

`demo_output/` holds three public-domain photographs from Wikimedia Commons:

- `obama.jpg` - official portrait of Barack Obama (US government work, public domain)
- `biden.jpg` - official portrait of Joe Biden (US government work, public domain)
- `solvay_1911.jpg` - the 1911 Solvay Conference (public domain, 1927 or earlier)

They are committed because a detection demo needs input that anyone can rerun.

## Tests

```bash
python -m pytest tests -q
```

They check that non-maximum suppression merges duplicates and keeps separate
boxes, that the Haar detector finds exactly one face in the portrait, and that
tiling finds more faces than a single pass on the group photo.
