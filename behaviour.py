"""
The two behaviour models: a per-person cheating detector and a whole-frame
cheating classifier, run with onnxruntime.

Both were trained in the exam_malpractice_training notebook and exported from
Ultralytics to ONNX. They are run here without Ultralytics so the server does
exactly what the desktop app will have to do when it runs the same files
locally: the pre-processing below reproduces Ultralytics' own (letterbox for
the detector, short-side resize + centre crop for the classifier), and the
detector's raw output is decoded and de-duplicated here (it was exported
without NMS).

Perception only: this turns a frame into a BehaviourObservation (two numbers
and a box). Deciding whether that means anything over time is
rules/behaviour.py's job.

Environment:
  PROCTOR_BEHAVIOUR=0           turn both models off
  PROCTOR_BEHAVIOUR_EVERY_N     run them on every Nth frame (default 1)
  PROCTOR_BEHAVIOUR_THREADS     onnxruntime threads per model (default 1)

Cost, measured on one laptop CPU core-set: the detector ~140 ms a frame, the
classifier ~10 ms. At one frame a second that is about another 0.15 of a core
per candidate, on top of the object model.
"""

from __future__ import annotations

import ast
import logging
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from model_assets import CHEATING_CLASSIFIER, MALPRACTICE_DETECTOR, verify_bundled
from observations import BehaviourObservation, BoundingBox

log = logging.getLogger("proctor-ai.behaviour")

CHEATING = "cheating"
# Ultralytics' defaults for prediction, so results match the notebook's.
_PAD_VALUE = 114
_MIN_BOX_CONFIDENCE = 0.25
_NMS_IOU = 0.7


def enabled() -> bool:
    return os.environ.get("PROCTOR_BEHAVIOUR", "1").strip().lower() not in ("0", "false", "off", "no")


def every_n_frames() -> int:
    try:
        return max(1, int(os.environ.get("PROCTOR_BEHAVIOUR_EVERY_N", "1")))
    except ValueError:
        return 1


# ---------------------------------------------------------------------------
# Pre- and post-processing. Pure functions of numpy arrays: unit-tested without
# a model (tests/test_behaviour_processing.py).
# ---------------------------------------------------------------------------


class Letterbox:
    """How a frame was fitted into the detector's square input, so boxes can be mapped back."""

    def __init__(self, scale: float, pad_left: int, pad_top: int, width: int, height: int) -> None:
        self.scale = scale
        self.pad_left = pad_left
        self.pad_top = pad_top
        self.width = width
        self.height = height


def letterbox(frame_bgr: np.ndarray, size: int) -> Tuple[np.ndarray, Letterbox]:
    """Ultralytics' LetterBox (auto=False, centred): scale to fit, pad with grey 114.
    Returns the NCHW float32 RGB input in 0..1 and how the frame was placed."""
    h, w = frame_bgr.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    img = frame_bgr if (new_w, new_h) == (w, h) else cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(_PAD_VALUE,) * 3)
    x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), Letterbox(r, left, top, w, h)


def classifier_input(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """Ultralytics' classify transforms: resize the short side to `size`, centre-crop a
    square, RGB, scale to 0..1 (no mean/std normalisation). NCHW float32."""
    h, w = frame_bgr.shape[:2]
    r = size / min(h, w)
    new_w, new_h = max(size, int(round(w * r))), max(size, int(round(h * r)))
    img = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, left = (new_h - size) // 2, (new_w - size) // 2
    img = img[top : top + size, left : left + size]
    x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of box `a` (x1,y1,x2,y2) with each row of `b`."""
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda r: np.clip(r[..., 2] - r[..., 0], 0, None) * np.clip(r[..., 3] - r[..., 1], 0, None)
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def decode_people(
    raw: np.ndarray,
    placement: Letterbox,
    cheating_index: int,
    min_confidence: float = _MIN_BOX_CONFIDENCE,
    iou: float = _NMS_IOU,
) -> List[Tuple[BoundingBox, float, float]]:
    """The detector's raw output ([1, 4 + classes, anchors]) as one entry per person:
    (normalised box, best class confidence, probability of "cheating").

    NMS is class-agnostic on purpose: each person gets one box and one verdict, rather
    than a "cheating" box and a "normal" box on top of each other."""
    preds = raw[0].T  # anchors x (cx, cy, w, h, class scores...)
    scores = preds[:, 4:]
    best = scores.max(axis=1)
    keep = best >= min_confidence
    if not keep.any():
        return []
    preds, scores, best = preds[keep], scores[keep], best[keep]
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)

    order = np.argsort(-best)
    chosen: List[int] = []
    while order.size:
        i = int(order[0])
        chosen.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[_iou(xyxy[i], xyxy[rest]) <= iou]

    people = []
    for i in chosen:
        x1, y1, x2, y2 = xyxy[i]
        # Undo the letterbox, then normalise to the original frame.
        x1 = (x1 - placement.pad_left) / placement.scale / placement.width
        x2 = (x2 - placement.pad_left) / placement.scale / placement.width
        y1 = (y1 - placement.pad_top) / placement.scale / placement.height
        y2 = (y2 - placement.pad_top) / placement.scale / placement.height
        x1, y1, x2, y2 = (float(np.clip(v, 0.0, 1.0)) for v in (x1, y1, x2, y2))
        box = BoundingBox(x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))
        people.append((box, float(best[i]), float(scores[i, cheating_index])))
    return people


def pick_candidate(
    people: Sequence[Tuple[BoundingBox, float, float]], face: Optional[BoundingBox]
) -> Optional[Tuple[BoundingBox, float, float]]:
    """The person box that is the candidate: the most confident one containing the
    primary face's centre, else the largest (the person nearest the camera)."""
    if not people:
        return None
    if face is not None:
        fx, fy = face.center
        holding = [
            p for p in people if p[0].x <= fx <= p[0].x + p[0].width and p[0].y <= fy <= p[0].y + p[0].height
        ]
        if holding:
            return max(holding, key=lambda p: p[1])
    return max(people, key=lambda p: p[0].area)


def _class_names(meta: Dict[str, str]) -> Dict[int, str]:
    """Ultralytics writes the class names into the ONNX metadata as a Python dict literal."""
    raw = meta.get("names")
    if not raw:
        raise ValueError("model has no class names in its metadata")
    names = ast.literal_eval(raw)
    return {int(k): str(v) for k, v in names.items()}


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------


class BehaviourModels:
    """Both models, loaded once per process and shared by every session."""

    def __init__(self) -> None:
        import onnxruntime as ort  # deferred: an optional dependency, as for speaker_embedding.py

        opts = ort.SessionOptions()
        try:
            opts.intra_op_num_threads = max(1, int(os.environ.get("PROCTOR_BEHAVIOUR_THREADS", "1")))
        except ValueError:
            opts.intra_op_num_threads = 1

        def load(model):
            sess = ort.InferenceSession(str(verify_bundled(model)), sess_options=opts, providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map
            names = _class_names(meta)
            cheating = [i for i, n in names.items() if n == CHEATING]
            if not cheating:
                raise ValueError(f"{model.filename}: no '{CHEATING}' class (has {sorted(names.values())})")
            size = int(sess.get_inputs()[0].shape[2])
            return sess, cheating[0], size

        self._det, self._det_cheating, self._det_size = load(MALPRACTICE_DETECTOR)
        self._cls, self._cls_cheating, self._cls_size = load(CHEATING_CLASSIFIER)
        self._det_input = self._det.get_inputs()[0].name
        self._cls_input = self._cls.get_inputs()[0].name
        # One InferenceSession may be run from several threads, but service.py's pool can run
        # several sessions' frames at once; one lock per model keeps memory use predictable.
        self._det_lock = threading.Lock()
        self._cls_lock = threading.Lock()

    def describe(self) -> Dict[str, object]:
        return {
            "detector": MALPRACTICE_DETECTOR.version,
            "classifier": CHEATING_CLASSIFIER.version,
            "every_n_frames": every_n_frames(),
        }

    def observe(self, frame_bgr: np.ndarray, face: Optional[BoundingBox]) -> BehaviourObservation:
        x, placement = letterbox(frame_bgr, self._det_size)
        with self._det_lock:
            raw = self._det.run(None, {self._det_input: x})[0]
        people = decode_people(raw, placement, self._det_cheating)
        candidate = pick_candidate(people, face)

        with self._cls_lock:
            probs = self._cls.run(None, {self._cls_input: classifier_input(frame_bgr, self._cls_size)})[0][0]

        return BehaviourObservation(
            detector_cheating=candidate[2] if candidate else None,
            detector_box=candidate[0] if candidate else None,
            detector_people=len(people),
            classifier_cheating=float(probs[self._cls_cheating]),
            detector_version=MALPRACTICE_DETECTOR.version,
            classifier_version=CHEATING_CLASSIFIER.version,
        )
