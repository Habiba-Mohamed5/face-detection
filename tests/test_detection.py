import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from detect_faces import Detection, detect_dnn, detect_haar, nms  # noqa: E402


def test_nms_merges_overlapping_boxes_and_keeps_separate_ones():
    boxes = [Detection(10, 10, 50, 50, 0.9), Detection(12, 12, 50, 50, 0.8), Detection(300, 300, 40, 40, 0.7)]
    kept = nms(boxes, 0.3)
    assert len(kept) == 2
    assert kept[0].score == 0.9


def test_haar_finds_the_portrait_face():
    image = cv2.imread(os.path.join('demo_output', 'obama.jpg'))
    assert image is not None
    faces = detect_haar(image)
    assert len(faces) >= 1


def test_tiling_finds_at_least_as_many_faces_as_a_single_pass():
    image = cv2.imread(os.path.join('demo_output', 'solvay_1911.jpg'))
    assert image is not None
    single = detect_dnn(image, confidence=0.6, tile=False)
    tiled = detect_dnn(image, confidence=0.6, tile=True)
    assert len(tiled) >= len(single)
    assert len(tiled) >= 15
