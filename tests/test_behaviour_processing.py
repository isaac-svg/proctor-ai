"""The behaviour models' pre- and post-processing, without the models: these are what the
desktop app will have to reproduce exactly, so their geometry is pinned down here."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from behaviour import classifier_input, decode_people, letterbox, pick_candidate
from observations import BoundingBox


def test_letterbox_fits_a_4_3_frame_into_the_square_with_grey_bars_top_and_bottom():
    frame = np.full((480, 640, 3), 200, np.uint8)
    x, placed = letterbox(frame, 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert placed.scale == 1.0 and placed.pad_left == 0 and placed.pad_top == 80
    assert np.allclose(x[0, :, 0, 0], 114 / 255)  # the pad
    assert np.allclose(x[0, :, 320, 320], 200 / 255)  # the image
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_letterbox_scales_a_large_frame_down_and_swaps_to_rgb():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:, :, 2] = 255  # red in BGR
    x, placed = letterbox(frame, 640)
    assert placed.scale == pytest.approx(1 / 3)
    assert placed.pad_top == 140
    assert x[0, 0, 320, 320] == pytest.approx(1.0) and x[0, 2, 320, 320] == pytest.approx(0.0)


def test_classifier_input_is_a_centre_crop_of_the_short_side():
    frame = np.zeros((480, 640, 3), np.uint8)
    # A band at the far left. Resized, 640x480 becomes 299x224 and the crop starts 37 px in;
    # the band ends at ~28 px, so it must not reach the input at all.
    frame[:, :60] = 255
    x = classifier_input(frame, 224)
    assert x.shape == (1, 3, 224, 224)
    assert x.max() == pytest.approx(0.0)


def _raw(rows, classes=2, anchors=50):
    """A detector output tensor [1, 4 + classes, anchors] holding `rows` of (cx, cy, w, h, scores...)."""
    out = np.zeros((1, 4 + classes, anchors), np.float32)
    for i, row in enumerate(rows):
        out[0, :, i] = row
    return out


def test_decode_maps_boxes_back_through_the_letterbox_and_normalises():
    _, placed = letterbox(np.zeros((480, 640, 3), np.uint8), 640)
    # A person centred in the image area: (320, 320) in the square is (320, 240) in the frame.
    people = decode_people(_raw([(320, 320, 200, 300, 0.9, 0.1)]), placed, cheating_index=0)
    assert len(people) == 1
    box, confidence, cheating = people[0]
    assert confidence == pytest.approx(0.9) and cheating == pytest.approx(0.9)
    assert box.x == pytest.approx(220 / 640) and box.width == pytest.approx(200 / 640)
    assert box.y == pytest.approx((320 - 150 - 80) / 480) and box.height == pytest.approx(300 / 480)


def test_one_person_gets_one_box_even_when_both_classes_fire():
    _, placed = letterbox(np.zeros((640, 640, 3), np.uint8), 640)
    raw = _raw([(320, 320, 200, 300, 0.30, 0.80), (322, 318, 205, 298, 0.70, 0.20)])
    people = decode_people(raw, placed, cheating_index=0)
    assert len(people) == 1
    assert people[0][2] == pytest.approx(0.30)  # the more confident box wins; its own cheating score is kept


def test_weak_boxes_are_dropped_and_separate_people_are_kept():
    _, placed = letterbox(np.zeros((640, 640, 3), np.uint8), 640)
    raw = _raw([(160, 320, 150, 300, 0.1, 0.8), (480, 320, 150, 300, 0.6, 0.3), (320, 50, 20, 20, 0.1, 0.1)])
    assert len(decode_people(raw, placed, cheating_index=0)) == 2


def test_the_candidate_is_the_person_around_the_face_else_the_nearest():
    left = (BoundingBox(0.0, 0.1, 0.4, 0.9), 0.8, 0.2)
    right_big = (BoundingBox(0.45, 0.0, 0.55, 1.0), 0.6, 0.9)
    face_on_left = BoundingBox(0.15, 0.2, 0.1, 0.12)
    assert pick_candidate([left, right_big], face_on_left) is left
    assert pick_candidate([left, right_big], None) is right_big
    assert pick_candidate([], face_on_left) is None
