"""
Prototype focus-loss detection for temperature-ramp video.

This module intentionally lives outside the installable ``autocvd`` package.
It observes image sharpness and requests a quick local autofocus only after a
sustained drop. It does not command the microscope or XY stage directly.
"""

import threading
import time

from PyQt5 import QtCore

from prototypes.thermal_drift_autofocus import measure_drift_tolerant_focus


class SustainedFocusDropDetector:
    """Track a healthy focus baseline and reject isolated low-score frames."""

    def __init__(
        self,
        *,
        warmup_samples=5,
        trigger_ratio=0.62,
        required_low_samples=3,
        baseline_alpha=0.08,
    ):
        self.warmup_samples = int(warmup_samples)
        self.trigger_ratio = float(trigger_ratio)
        self.required_low_samples = int(required_low_samples)
        self.baseline_alpha = float(baseline_alpha)
        if self.warmup_samples < 1:
            raise ValueError("warmup_samples must be at least 1.")
        if not 0.0 < self.trigger_ratio < 1.0:
            raise ValueError("trigger_ratio must be between 0 and 1.")
        if self.required_low_samples < 1:
            raise ValueError("required_low_samples must be at least 1.")
        if not 0.0 < self.baseline_alpha <= 1.0:
            raise ValueError("baseline_alpha must be between 0 and 1.")
        self.reset()

    def reset(self):
        self._warmup_scores = []
        self.baseline = None
        self.low_count = 0
        self.last_ratio = None

    def accept_autofocus_result(
        self,
        *,
        start_score,
        best_score,
        minimum_baseline_fraction=0.75,
        minimum_improvement_ratio=1.10,
    ):
        """
        Update the trusted reference only when the autofocus result is credible.

        A real growth sample can change contrast while remaining focused, so a
        lower score is accepted when the Z search produced a clear improvement.
        A weak result that neither approaches the trusted baseline nor improves
        on its starting point leaves the old baseline intact.
        """
        start_score = float(start_score)
        best_score = float(best_score)
        self.low_count = 0
        self._warmup_scores = []
        self.last_ratio = None
        if best_score <= 0.0:
            return False
        if self.baseline is None:
            self.baseline = best_score
            return True

        baseline_fraction = best_score / max(float(self.baseline), 1e-12)
        improvement_ratio = best_score / max(start_score, 1e-12)
        accepted = (
            baseline_fraction >= float(minimum_baseline_fraction)
            or improvement_ratio >= float(minimum_improvement_ratio)
        )
        if accepted:
            self.baseline = best_score
        return accepted

    def observe(self, score):
        score = float(score)
        if score <= 0.0:
            self.low_count = 0
            return None

        if self.baseline is None:
            self._warmup_scores.append(score)
            if len(self._warmup_scores) >= self.warmup_samples:
                ordered = sorted(self._warmup_scores)
                self.baseline = float(ordered[len(ordered) // 2])
                self._warmup_scores = []
            return None

        ratio = score / max(float(self.baseline), 1e-12)
        self.last_ratio = ratio
        if ratio < self.trigger_ratio:
            self.low_count += 1
            if self.low_count >= self.required_low_samples:
                self.low_count = 0
                return {
                    "score": score,
                    "baseline": float(self.baseline),
                    "ratio": ratio,
                }
            return None

        self.low_count = 0
        # Follow normal optical changes slowly without allowing one strong
        # detail spike to make the detector unnecessarily sensitive.
        capped_score = min(score, float(self.baseline) * 1.25)
        self.baseline = (
            (1.0 - self.baseline_alpha) * float(self.baseline)
            + self.baseline_alpha * capped_score
        )
        return None


class FocusMaintenanceThread(QtCore.QThread):
    focus_drop_detected = QtCore.pyqtSignal(float, float, float)
    status_message = QtCore.pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        *,
        sample_interval_s=1.0,
        cooldown_s=20.0,
        resume_holdoff_s=3.0,
        warmup_samples=5,
        trigger_ratio=0.62,
        required_low_samples=3,
    ):
        super().__init__(parent)
        self.sample_interval_s = float(sample_interval_s)
        self.cooldown_s = float(cooldown_s)
        self.resume_holdoff_s = float(resume_holdoff_s)
        self.detector = SustainedFocusDropDetector(
            warmup_samples=warmup_samples,
            trigger_ratio=trigger_ratio,
            required_low_samples=required_low_samples,
        )

        self._condition = threading.Condition()
        self._running = True
        self._active = False
        self._suspended = False
        self._latest_frame = None
        self._next_sample_time = 0.0
        self._holdoff_until = 0.0
        self._last_trigger_time = float("-inf")
        self._last_status_time = 0.0
        self._fast_retry_armed = False
        self._fast_retry_requested = False

    def start_monitoring(self):
        with self._condition:
            self._active = True
            self._suspended = False
            self._latest_frame = None
            self._next_sample_time = 0.0
            self._holdoff_until = 0.0
            self._last_trigger_time = float("-inf")
            self._fast_retry_armed = False
            self._fast_retry_requested = False
            self.detector.reset()
            self._condition.notify_all()

    def stop_monitoring(self):
        with self._condition:
            self._active = False
            self._suspended = False
            self._latest_frame = None
            self._fast_retry_armed = False
            self._fast_retry_requested = False
            self.detector.reset()
            self._condition.notify_all()

    def autofocus_started(self):
        with self._condition:
            self._suspended = True
            self._latest_frame = None
            self._condition.notify_all()

    def autofocus_finished(
        self,
        *,
        start_score=None,
        best_score=None,
        allow_fast_retry=False,
    ):
        with self._condition:
            accepted = False
            if start_score is not None and best_score is not None:
                accepted = self.detector.accept_autofocus_result(
                    start_score=start_score,
                    best_score=best_score,
                )
            self._fast_retry_armed = bool(allow_fast_retry and not accepted)
            self._fast_retry_requested = False
            self._suspended = False
            now = time.monotonic()
            self._last_trigger_time = now
            self._holdoff_until = now + self.resume_holdoff_s
            self._next_sample_time = self._holdoff_until
            self._condition.notify_all()

    def autofocus_failed(self):
        with self._condition:
            self._fast_retry_armed = False
            self._fast_retry_requested = False
            self._suspended = False
            now = time.monotonic()
            self._last_trigger_time = now
            self._holdoff_until = now + self.resume_holdoff_s
            self._next_sample_time = self._holdoff_until
            self._condition.notify_all()

    def consume_fast_retry_request(self):
        with self._condition:
            requested = bool(self._fast_retry_requested)
            self._fast_retry_requested = False
            return requested

    def submit_frame(self, frame, marker=None):
        now = time.monotonic()
        with self._condition:
            if (
                not self._active
                or self._suspended
                or now < self._holdoff_until
                or now < self._next_sample_time
            ):
                return
            self._latest_frame = (frame.copy(), marker)
            self._next_sample_time = now + self.sample_interval_s
            self._condition.notify_all()

    def stop(self):
        with self._condition:
            self._running = False
            self._active = False
            self._latest_frame = None
            self._condition.notify_all()

    def run(self):
        while True:
            with self._condition:
                while self._running and (
                    not self._active
                    or self._suspended
                    or self._latest_frame is None
                ):
                    self._condition.wait()
                if not self._running:
                    return
                frame, marker = self._latest_frame
                self._latest_frame = None

            try:
                score = float(measure_drift_tolerant_focus(frame)["score"])
            except Exception as exc:
                self._emit_status_throttled(
                    f"[FOCUS MONITOR] Sharpness measurement failed: {exc}"
                )
                continue

            with self._condition:
                if not self._active or self._suspended:
                    continue
                result = self.detector.observe(score)
                if (
                    self._fast_retry_armed
                    and self.detector.last_ratio is not None
                    and self.detector.last_ratio >= self.detector.trigger_ratio
                ):
                    self._fast_retry_armed = False
                if result is None:
                    continue
                now = time.monotonic()
                fast_retry = self._fast_retry_armed
                if not fast_retry and now - self._last_trigger_time < self.cooldown_s:
                    continue
                self._last_trigger_time = now
                self._fast_retry_armed = False
                self._fast_retry_requested = fast_retry

            self.focus_drop_detected.emit(
                float(result["score"]),
                float(result["baseline"]),
                float(result["ratio"]),
            )

    def _emit_status_throttled(self, message):
        now = time.monotonic()
        if now - self._last_status_time < 5.0:
            return
        self._last_status_time = now
        self.status_message.emit(str(message))
