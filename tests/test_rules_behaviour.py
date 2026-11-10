from helpers import frame, run_frames, types
from observations import BehaviourObservation, BoundingBox
from pipeline import ProctorPipeline
from pipeline_config import PipelineConfig
from rules.behaviour import BehaviourRule

CFG = PipelineConfig()
BOX = BoundingBox(0.3, 0.2, 0.4, 0.7)


def seen(det=None, cls=None, people=1):
    """A frame with a face, and what the two models said about it."""

    def make(t):
        f = frame(t)
        f.behaviour = BehaviourObservation(
            detector_cheating=det,
            detector_box=BOX if det is not None else None,
            detector_people=people if det is not None else 0,
            classifier_cheating=cls,
            detector_version="det-test",
            classifier_version="cls-test",
        )
        return f

    return make


honest = seen(det=0.1, cls=0.2)
detector_only = seen(det=0.8, cls=0.3)
classifier_only = seen(det=0.1, cls=0.9)
both = seen(det=0.8, cls=0.9)


def test_a_few_cheating_frames_are_not_an_alert():
    rule = BehaviourRule(CFG)
    ev = run_frames(rule, 0, 10, honest) + run_frames(rule, 10, 3, both) + run_frames(rule, 13, 20, honest)
    assert ev == []


def test_one_model_alone_is_only_low():
    for make in (detector_only, classifier_only):
        rule = BehaviourRule(CFG)
        ev = run_frames(rule, 0, 5, honest) + run_frames(rule, 5, 20, make)
        assert types(ev) == ["BEHAVIOUR_SUSPECTED"]
        assert ev[0].severity == "LOW"
        assert len(ev[0].details["models_agreeing"]) == 1


def test_both_models_agreeing_is_medium_and_never_higher():
    rule = BehaviourRule(CFG)
    ev = run_frames(rule, 0, 5, honest) + run_frames(rule, 5, 60, both)
    assert types(ev) == ["BEHAVIOUR_SUSPECTED"]
    assert ev[0].severity == "MEDIUM"
    assert ev[0].details["models_agreeing"] == ["detector", "classifier"]
    assert ev[0].evidence is True


def test_the_alert_carries_scores_confidence_and_model_versions():
    rule = BehaviourRule(CFG)
    ev = run_frames(rule, 0, 20, both)
    d = ev[0].details
    assert d["detector_score"] == 0.8 and d["classifier_score"] == 0.9
    assert d["detector_version"] == "det-test" and d["classifier_version"] == "cls-test"
    assert ev[0].confidence == 0.85


def test_a_second_model_joining_upgrades_low_to_medium():
    rule = BehaviourRule(CFG)
    ev = run_frames(rule, 0, 12, detector_only) + run_frames(rule, 12, 15, both)
    assert [e.severity for e in ev] == ["LOW", "MEDIUM"]


def test_a_low_right_after_a_medium_adds_nothing():
    rule = BehaviourRule(CFG)
    ev = run_frames(rule, 0, 20, both) + run_frames(rule, 20, 15, honest) + run_frames(rule, 35, 20, detector_only)
    assert [e.severity for e in ev] == ["MEDIUM"]


def test_repeats_inside_the_cooldown_are_one_alert():
    rule = BehaviourRule(CFG)
    ev = []
    t = 0
    for _ in range(4):  # four separate episodes inside two minutes
        ev += run_frames(rule, t, 15, both)
        ev += run_frames(rule, t + 15, 10, honest)
        t += 25
    assert len(ev) == 1
    ev += run_frames(rule, CFG.behaviour_cooldown_s + 30, 15, both)
    assert len(ev) == 2


def test_nobody_in_view_is_never_judged():
    rule = BehaviourRule(CFG)

    def empty(t):
        f = seen(det=0.9, cls=0.9)(t)
        f.faces = []
        return f

    assert run_frames(rule, 0, 60, empty) == []


def test_frames_the_models_skipped_neither_fake_nor_break_an_episode():
    rule = BehaviourRule(CFG)
    skipped = lambda t: frame(t)  # behaviour is None: the models did not run on this frame
    ev = []
    for i in range(30):
        ev += rule.on_frame((both if i % 2 == 0 else skipped)(i))
    assert types(ev) == ["BEHAVIOUR_SUSPECTED"]


def test_the_candidates_box_is_marked_on_evidence_only_during_an_episode():
    pipe = ProctorPipeline(CFG)
    for i in range(5):
        pipe.on_frame(honest(i))
    assert ("behaviour", BOX) not in pipe.annotations()
    for i in range(5, 20):
        pipe.on_frame(both(i))
    assert ("behaviour", BOX) in pipe.annotations()


def test_other_people_boxed_are_reported():
    rule = BehaviourRule(CFG)
    ev = run_frames(rule, 0, 20, seen(det=0.8, cls=0.9, people=2))
    assert ev[0].details["other_people_boxed"] == 1


def test_a_covered_camera_mutes_the_rule():
    pipe = ProctorPipeline(CFG)
    from observations import FrameQuality

    def covered(t):
        f = both(t)
        f.quality = FrameQuality(mean_luma=5.0, luma_std=1.0, sharpness=1.0, motion=5.0)
        return f

    ev = []
    for i in range(40):
        ev += pipe.on_frame(covered(i))
    assert "BEHAVIOUR_SUSPECTED" not in types(ev)
