"""
Behaviour that resembles cheating, as judged by the two behaviour models.

Both models answer "cheating or normal?" for one frame, and both are wrong
often enough (about one honest frame in six for the detector on its own
validation set) that a single frame means nothing. So:

- each model feeds its own RatioEpisode: an episode needs most of an
  8-second window above that model's threshold;
- one model's episode is LOW: worth a look, never an accusation;
- both models in an episode at once is MEDIUM: two models trained on
  different data agreeing is real corroboration;
- nothing here is HIGH or CRITICAL until the models have been measured on
  real exam footage.

The candidate is only judged while a face is in view: the classifier has no
"nobody here" answer and rates an empty frame about 50/50.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

from observations import AlertEvent, BoundingBox, FrameObservation
from pipeline_config import PipelineConfig
from rules.episodes import AlertGate, RatioEpisode

ALERT_TYPE = "BEHAVIOUR_SUSPECTED"


class BehaviourRule:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg

        def episode() -> RatioEpisode:
            return RatioEpisode(
                window_s=cfg.behaviour_window_s,
                on_ratio=cfg.behaviour_on_ratio,
                min_samples=cfg.behaviour_min_samples,
                off_ratio=cfg.behaviour_off_ratio,
            )

        self._detector = episode()
        self._classifier = episode()
        self._gate = AlertGate()
        self._last_medium: Optional[float] = None
        # (ts, detector score, classifier score) over the window, for the alert's numbers.
        self._recent: Deque[Tuple[float, Optional[float], Optional[float]]] = deque()
        self._last_box: Optional[BoundingBox] = None

    @property
    def active(self) -> bool:
        return self._detector.is_active or self._classifier.is_active

    def annotation(self) -> List[Tuple[str, BoundingBox]]:
        """The candidate's box, marked on the evidence frame while an episode is running."""
        if self.active and self._last_box is not None:
            return [("behaviour", self._last_box)]
        return []

    def _mean(self, index: int, ts: float) -> Optional[float]:
        values = [s[index] for s in self._recent if s[0] >= ts - self.cfg.behaviour_window_s and s[index] is not None]
        return round(sum(values) / len(values), 3) if values else None

    def on_frame(self, obs: FrameObservation) -> List[AlertEvent]:
        b = obs.behaviour
        # No sample at all when the models didn't run or nobody is in view, so a skipped
        # frame or a candidate briefly out of frame can neither fake nor break an episode.
        if b is None or obs.primary is None:
            return []
        ts = obs.ts
        cfg = self.cfg
        self._last_box = b.detector_box
        self._recent.append((ts, b.detector_cheating, b.classifier_cheating))
        while self._recent and self._recent[0][0] < ts - cfg.behaviour_window_s:
            self._recent.popleft()

        started = False
        # A face in view with no person box is the detector saying "nothing to report".
        detector = self._detector.update((b.detector_cheating or 0.0) >= cfg.behaviour_detector_threshold, ts)
        started |= detector == "start"
        if b.classifier_cheating is not None:
            classifier = self._classifier.update(b.classifier_cheating >= cfg.behaviour_classifier_threshold, ts)
            started |= classifier == "start"
        if not started:
            return []

        agreeing = [
            name for name, ep in (("detector", self._detector), ("classifier", self._classifier)) if ep.is_active
        ]
        both = len(agreeing) == 2
        if both:
            if not self._gate.allow("MEDIUM", ts, cfg.behaviour_cooldown_s):
                return []
            self._last_medium = ts
        else:
            # A LOW right after a MEDIUM for the same behaviour adds nothing.
            if self._last_medium is not None and ts - self._last_medium < cfg.behaviour_cooldown_s:
                return []
            if not self._gate.allow("LOW", ts, cfg.behaviour_cooldown_s):
                return []

        detector_score = self._mean(1, ts)
        classifier_score = self._mean(2, ts)
        scores = [s for name, s in (("detector", detector_score), ("classifier", classifier_score)) if name in agreeing and s is not None]
        window = int(cfg.behaviour_window_s)
        details = {
            "models_agreeing": agreeing,
            "detector_score": detector_score,
            "classifier_score": classifier_score,
            "detector_version": b.detector_version,
            "classifier_version": b.classifier_version,
            "window_s": window,
        }
        if b.detector_people > 1:
            details["other_people_boxed"] = b.detector_people - 1
        return [
            AlertEvent(
                alert_type=ALERT_TYPE,
                severity="MEDIUM" if both else "LOW",
                ts=ts,
                description=(
                    f"Both behaviour models rated most of the last {window} seconds as resembling cheating."
                    if both
                    else f"The behaviour {agreeing[0]} rated most of the last {window} seconds as resembling cheating."
                ),
                details=details,
                confidence=round(sum(scores) / len(scores), 3) if scores else None,
                evidence=True,
            )
        ]
