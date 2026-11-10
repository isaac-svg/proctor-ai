"""The two shipped behaviour models, loaded for real (skipped where onnxruntime or OpenCV is
missing). Checks that the files are the pinned ones, load, and produce scores in range;
how good the scores are is measured on video in the training notebook, not here."""

import shutil

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

import behaviour
from model_assets import BUNDLED_DIR, CHEATING_CLASSIFIER, MALPRACTICE_DETECTOR, ModelIntegrityError, verify_bundled
from observations import BoundingBox


@pytest.fixture(scope="module")
def models():
    return behaviour.BehaviourModels()


def test_the_shipped_files_match_their_pins():
    for model in (MALPRACTICE_DETECTOR, CHEATING_CLASSIFIER):
        assert verify_bundled(model).name == model.filename


def test_a_swapped_model_file_is_refused(tmp_path):
    shutil.copy(BUNDLED_DIR / CHEATING_CLASSIFIER.filename, tmp_path / CHEATING_CLASSIFIER.filename)
    with open(tmp_path / CHEATING_CLASSIFIER.filename, "r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 0xFF]))
    with pytest.raises(ModelIntegrityError):
        verify_bundled(CHEATING_CLASSIFIER, tmp_path)
    with pytest.raises(ModelIntegrityError):
        verify_bundled(MALPRACTICE_DETECTOR, tmp_path)  # missing


def test_scores_are_probabilities_and_carry_the_model_versions(models):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    obs = models.observe(frame, BoundingBox(0.4, 0.2, 0.2, 0.25))
    assert 0.0 <= obs.classifier_cheating <= 1.0
    assert obs.detector_cheating is None or 0.0 <= obs.detector_cheating <= 1.0
    assert obs.detector_version == MALPRACTICE_DETECTOR.version
    assert obs.classifier_version == CHEATING_CLASSIFIER.version


def test_an_empty_grey_frame_has_nobody_to_box(models):
    obs = models.observe(np.full((480, 640, 3), 128, np.uint8), None)
    assert obs.detector_people == 0 and obs.detector_cheating is None and obs.detector_box is None


def test_the_models_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("PROCTOR_BEHAVIOUR", "0")
    assert behaviour.enabled() is False
    monkeypatch.setenv("PROCTOR_BEHAVIOUR_EVERY_N", "3")
    assert behaviour.every_n_frames() == 3
