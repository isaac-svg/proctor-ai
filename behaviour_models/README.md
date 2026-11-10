# Behaviour models

Two ONNX models that each answer one question about a webcam frame: does this look like cheating?
They are loaded by `behaviour.py` and judged over time by `rules/behaviour.py`. The service refuses to
load either file unless it matches the SHA-256 pinned in `model_assets.py`.

| File | Task | Trained on | Input | Output | Version |
|---|---|---|---|---|---|
| `malpractice_det.onnx` | YOLO11n detection | Roboflow *exam-malpractice-detection2*, version 18 | 1×3×640×640, letterboxed | 1×6×8400: box + `cheating`, `normal` (no NMS) | `malpractice-det-2026-11-10` |
| `oep_cls.onnx` | YOLO11n-cls classification | OEP webcam videos, one frame a second, labelled from `gt.txt` | 1×3×224×224, short side resized, centre crop | 1×2 probabilities: `cheating`, `normal` | `oep-cls-2026-11-10` |

Both were trained in the `exam_malpractice_training` notebook and exported with Ultralytics 8.4.208
(`format=onnx, simplify=True, opset=12`, fixed input size). The class names are in each file's metadata.

SHA-256:

```
b3f447460213a5760a7fda797e43f33d29521d59432ac9e27f9822df43ef56c4  malpractice_det.onnx
0519e1563d99ee033742667d400da80e27cfd02e9e944cbca76f1e601d521f48  oep_cls.onnx
```

## How good they are

Detector, on its own validation set (normalised confusion matrix, by true class):

| | true `cheating` | true `normal` |
|---|---|---|
| predicted `cheating` | 0.82 | 0.17 |
| predicted `normal` | 0.17 | 0.82 |
| missed (no box) | 0.01 | 0.02 |

Precision ≈ 0.76, recall ≈ 0.78, mAP50 ≈ 0.81, mAP50-95 ≈ 0.54. Validation stopped improving
around epoch 35.

Classifier: not measured yet.

These are single-frame numbers on images like the training data. In a real exam almost every frame
is honest, so one honest frame in six labelled `cheating` would flood a proctor. That is why the
rule needs most of an 8-second window, keeps one model alone at LOW and both together at MEDIUM,
and why neither model can raise anything higher. Before raising severities or lowering thresholds,
measure **false alerts per hour of honest exam footage** with the rule in the loop.

Cost on one laptop CPU: detector ~140 ms a frame, classifier ~10 ms.

## Licences

- Roboflow *exam-malpractice-detection2*: CC BY 4.0. Commercial use is allowed with attribution:
  credit "proctorAitb, exam-malpractice-detection2, Roboflow Universe" wherever the product lists
  its data sources.
- OEP (Online Exam Proctoring dataset): check its terms of use before the classifier ships in a paid
  product; it was released for research.

## Replacing a model

1. Export to ONNX with the same settings (fixed input size, opset 12, no NMS).
2. Replace the file here and update its `sha256` and `version` in `model_assets.py`.
3. Update the numbers above, and run `pytest tests/test_behaviour_models.py`.

Only ever ship the `.onnx` files. The `.pt` files from training are Python pickles, which can run
code when loaded.
