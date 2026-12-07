"""
Prototype image-based XY-stage compensation for thermal sample drift.

This module intentionally lives outside the installable ``autocvd`` package.
"""

import threading
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui


def _as_gray_float32(frame):
    if frame is None:
        raise ValueError("Drift tracking frame cannot be None.")

    if isinstance(frame, QtGui.QImage):
        image = frame.convertToFormat(QtGui.QImage.Format_Grayscale8)
        width = image.width()
        height = image.height()
        ptr = image.bits()
        ptr.setsize(image.bytesPerLine() * height)
        array = np.frombuffer(ptr, dtype=np.uint8).reshape(
            height,
            image.bytesPerLine(),
        )
        return array[:, :width].astype(np.float32, copy=True)

    array = np.asarray(frame)
    if array.ndim == 2:
        return array.astype(np.float32, copy=True)
    if array.ndim == 3 and array.shape[2] >= 3:
        array = array.astype(np.float32, copy=False)
        return (
            0.114 * array[..., 0]
            + 0.587 * array[..., 1]
            + 0.299 * array[..., 2]
        )
    raise ValueError(f"Unsupported drift tracking frame shape: {array.shape}")


def prepare_registration_frame(frame, max_dimension=700):
    """Prepare a contrast-normalized image for phase-correlation tracking."""
    gray = _as_gray_float32(frame)
    if min(gray.shape) < 32:
        raise ValueError("Drift tracking frame is too small.")

    height, width = gray.shape
    border_y = max(2, int(height * 0.04))
    border_x = max(2, int(width * 0.04))
    gray = gray[border_y:height - border_y, border_x:width - border_x]

    scale = min(1.0, float(max_dimension) / float(max(gray.shape)))
    if scale < 1.0:
        target_width = max(32, int(round(gray.shape[1] * scale)))
        target_height = max(32, int(round(gray.shape[0] * scale)))
        gray = cv2.resize(
            gray,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

    low = float(np.percentile(gray, 2.0))
    high = float(np.percentile(gray, 98.0))
    intensity_range = max(high - low, 1.0)
    normalized = np.clip((gray - low) / intensity_range, 0.0, 1.0)
    background = cv2.GaussianBlur(normalized, (0, 0), sigmaX=5.0)
    detail = normalized - background
    detail -= float(detail.mean())
    detail_std = float(detail.std())
    if detail_std > 1e-6:
        detail /= detail_std

    return np.ascontiguousarray(detail, dtype=np.float32), float(scale)


def estimate_translation(reference, current):
    """
    Estimate current-frame translation relative to the reference frame.

    Positive X means the sample appears to have moved right in the image;
    negative X means it appears to have moved left.
    """
    reference_prepared, reference_scale = prepare_registration_frame(reference)
    current_prepared, current_scale = prepare_registration_frame(current)
    if reference_prepared.shape != current_prepared.shape:
        raise ValueError(
            "Reference and current drift frames must have the same resolution."
        )

    height, width = reference_prepared.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    (shift_x, shift_y), response = cv2.phaseCorrelate(
        reference_prepared,
        current_prepared,
        window,
    )
    scale = min(reference_scale, current_scale)
    return {
        "shift_x_pixels": float(shift_x / scale),
        "shift_y_pixels": float(shift_y / scale),
        "confidence": float(response),
    }


def compute_stage_x_correction(
    shift_x_pixels,
    pixels_per_micron,
    *,
    deadband_pixels=12.0,
    max_correction_microns=50.0,
    correction_gain=1.0,
):
    """
    Convert image X drift to the opposite stage X move.

    A negative image shift (sample moved left) produces a positive stage move
    (stage moves right), matching the requested compensation direction.
    """
    shift_x_pixels = float(shift_x_pixels)
    pixels_per_micron = float(pixels_per_micron)
    if pixels_per_micron <= 0.0:
        raise ValueError("pixels_per_micron must be positive.")
    if abs(shift_x_pixels) < float(deadband_pixels):
        return 0

    correction = (
        -shift_x_pixels
        / pixels_per_micron
        * float(correction_gain)
    )
    correction = float(
        np.clip(
            correction,
            -abs(float(max_correction_microns)),
            abs(float(max_correction_microns)),
        )
    )
    return int(round(correction))


def compute_stage_x_correction_from_response(
    shift_x_pixels,
    pixels_per_stage_unit,
    *,
    deadband_pixels=12.0,
    max_correction_stage_units=200,
    correction_gain=0.8,
):
    """Convert image drift using a measured signed stage response."""
    shift_x_pixels = float(shift_x_pixels)
    pixels_per_stage_unit = float(pixels_per_stage_unit)
    if abs(pixels_per_stage_unit) < 1e-6:
        raise ValueError("pixels_per_stage_unit is too small.")
    if abs(shift_x_pixels) < float(deadband_pixels):
        return 0

    correction = (
        -shift_x_pixels
        / pixels_per_stage_unit
        * float(correction_gain)
    )
    correction = float(
        np.clip(
            correction,
            -abs(int(max_correction_stage_units)),
            abs(int(max_correction_stage_units)),
        )
    )
    rounded = int(round(correction))
    if rounded == 0 and correction != 0.0:
        return 1 if correction > 0.0 else -1
    return rounded


def refine_stage_response_from_correction(
    previous_shift_x,
    current_shift_x,
    actual_stage_delta,
    prior_pixels_per_stage_unit,
    *,
    minimum_image_response_pixels=2.0,
):
    """Update the signed stage response using a completed correction move."""
    actual_stage_delta = int(actual_stage_delta)
    if actual_stage_delta == 0:
        return float(prior_pixels_per_stage_unit), None

    image_response = float(current_shift_x) - float(previous_shift_x)
    measured_response = image_response / float(actual_stage_delta)
    if (
        abs(image_response) < float(minimum_image_response_pixels)
        or abs(measured_response) < 0.01
    ):
        return float(prior_pixels_per_stage_unit), None

    prior_response = float(prior_pixels_per_stage_unit)
    error_worsened = abs(float(current_shift_x)) > abs(float(previous_shift_x))
    direction_changed = np.sign(measured_response) != np.sign(prior_response)
    if error_worsened or direction_changed:
        return float(measured_response), float(measured_response)

    refined_response = 0.8 * prior_response + 0.2 * measured_response
    return float(refined_response), float(measured_response)


def calibration_probe_stage_units(pixels_per_micron):
    """
    Choose a small initial probe targeting roughly 30 image pixels.

    The worker expands this probe only when the measured response is too small,
    which also supports Prior controllers configured in 0.1-micron units.
    """
    pixels_per_micron = float(pixels_per_micron)
    if pixels_per_micron <= 0.0:
        raise ValueError("pixels_per_micron must be positive.")
    return max(2, min(25, int(round(30.0 / pixels_per_micron))))


class LateralDriftCompensationThread(QtCore.QThread):
    stage_move_requested = QtCore.pyqtSignal(str, int, float, float, float)
    status_message = QtCore.pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        *,
        sample_interval_s=1.0,
        move_settle_s=0.6,
        minimum_correction_interval_s=2.0,
        deadband_pixels=12.0,
        minimum_confidence=0.15,
        max_correction_stage_units=200,
        max_session_offset_stage_units=2000,
    ):
        super().__init__(parent)
        self.sample_interval_s = float(sample_interval_s)
        self.move_settle_s = float(move_settle_s)
        self.minimum_correction_interval_s = float(
            minimum_correction_interval_s
        )
        self.deadband_pixels = float(deadband_pixels)
        self.minimum_confidence = float(minimum_confidence)
        self.max_correction_stage_units = int(max_correction_stage_units)
        self.max_session_offset_stage_units = int(
            max_session_offset_stage_units
        )

        self._condition = threading.Condition()
        self._running = True
        self._active = False
        self._suspended = False
        self._awaiting_move = False
        self._latest_frame = None
        self._reference_frame = None
        self._pixels_per_micron = None
        self._pixels_per_stage_unit = None
        self._calibration_probe_units = None
        self._calibration_probe_actual_delta = 0
        self._calibration_max_probe_units = 100
        self._calibration_capture_pending = False
        self._objective = None
        self._resolution = None
        self._next_sample_time = 0.0
        self._holdoff_until = 0.0
        self._last_correction_time = 0.0
        self._pending_stage_delta = 0
        self._pending_move_kind = None
        self._pending_shift_x = None
        self._session_stage_offset = 0
        self._last_status_time = 0.0
        self._pending_shift_magnitude = None
        self._verify_shift_magnitude = None
        self._verify_shift_x = None
        self._verify_stage_delta = 0

    def start_tracking(
        self,
        pixels_per_micron,
        *,
        objective,
        resolution,
        initial_pixels_per_stage_unit=None,
    ):
        if initial_pixels_per_stage_unit is not None:
            initial_pixels_per_stage_unit = float(
                initial_pixels_per_stage_unit
            )
            if abs(initial_pixels_per_stage_unit) < 0.01:
                raise ValueError(
                    "initial_pixels_per_stage_unit is too small."
                )

        with self._condition:
            self._active = True
            self._suspended = False
            self._awaiting_move = False
            self._latest_frame = None
            self._reference_frame = None
            self._pixels_per_micron = float(pixels_per_micron)
            self._pixels_per_stage_unit = initial_pixels_per_stage_unit
            self._calibration_probe_units = calibration_probe_stage_units(
                pixels_per_micron
            )
            self._calibration_probe_actual_delta = 0
            self._calibration_capture_pending = False
            self._objective = int(objective)
            self._resolution = tuple(int(value) for value in resolution)
            self._next_sample_time = 0.0
            self._holdoff_until = 0.0
            self._last_correction_time = 0.0
            self._pending_stage_delta = 0
            self._pending_move_kind = None
            self._pending_shift_x = None
            self._session_stage_offset = 0
            self._pending_shift_magnitude = None
            self._verify_shift_magnitude = None
            self._verify_shift_x = None
            self._verify_stage_delta = 0
            self._condition.notify_all()

    def stop_tracking(self):
        with self._condition:
            self._active = False
            self._suspended = False
            self._awaiting_move = False
            self._latest_frame = None
            self._reference_frame = None
            self._pending_stage_delta = 0
            self._pending_move_kind = None
            self._pending_shift_x = None
            self._calibration_capture_pending = False
            self._pending_shift_magnitude = None
            self._verify_shift_magnitude = None
            self._verify_shift_x = None
            self._verify_stage_delta = 0
            self._condition.notify_all()

    def set_suspended(self, suspended):
        with self._condition:
            self._suspended = bool(suspended)
            if not suspended:
                self._holdoff_until = time.monotonic() + self.move_settle_s
            self._condition.notify_all()

    def is_calibrated(self):
        with self._condition:
            return self._pixels_per_stage_unit is not None

    def stage_response(self):
        with self._condition:
            if self._pixels_per_stage_unit is None:
                return None
            return float(self._pixels_per_stage_unit)

    def reanchor(self, reset_session_offset=True):
        with self._condition:
            self._reference_frame = None
            self._latest_frame = None
            self._awaiting_move = False
            self._pending_stage_delta = 0
            self._pending_move_kind = None
            self._pending_shift_x = None
            self._calibration_capture_pending = False
            self._pending_shift_magnitude = None
            self._verify_shift_magnitude = None
            self._verify_shift_x = None
            self._verify_stage_delta = 0
            if reset_session_offset:
                self._session_stage_offset = 0
            self._holdoff_until = time.monotonic() + self.move_settle_s
            self._condition.notify_all()

    def submit_frame(self, frame, marker=None):
        now = time.monotonic()
        with self._condition:
            if (
                not self._active
                or self._suspended
                or self._awaiting_move
                or now < self._holdoff_until
                or now < self._next_sample_time
            ):
                return
            self._latest_frame = (frame.copy(), marker)
            self._next_sample_time = now + self.sample_interval_s
            self._condition.notify_all()

    def stage_move_deferred(self):
        with self._condition:
            self._pending_stage_delta = 0
            self._pending_move_kind = None
            self._pending_shift_x = None
            self._pending_shift_magnitude = None
            self._awaiting_move = False
            self._reference_frame = None
            self._latest_frame = None
            self._calibration_capture_pending = False
            self._verify_shift_magnitude = None
            self._verify_shift_x = None
            self._verify_stage_delta = 0
            self._holdoff_until = time.monotonic() + 1.0
            self._condition.notify_all()

    def stage_move_finished(self, success, actual_stage_delta=0):
        with self._condition:
            move_kind = self._pending_move_kind
            requested_delta = int(self._pending_stage_delta)
            actual_stage_delta = int(actual_stage_delta)
            pending_shift_magnitude = self._pending_shift_magnitude
            pending_shift_x = self._pending_shift_x

            self._pending_stage_delta = 0
            self._pending_move_kind = None
            self._pending_shift_x = None
            self._pending_shift_magnitude = None
            self._awaiting_move = False
            self._holdoff_until = time.monotonic() + self.move_settle_s

            if not success:
                self._active = False
                self._verify_shift_magnitude = None
                self.status_message.emit(
                    "[DRIFT SAFETY] Compensation stopped because the Prior "
                    "stage move failed."
                )
                self._condition.notify_all()
                return

            if requested_delta != 0 and actual_stage_delta == 0:
                self._active = False
                self.status_message.emit(
                    "[DRIFT SAFETY] Compensation stopped because the Prior "
                    "stage position did not change after a move command."
                )
                self._condition.notify_all()
                return

            if move_kind == "calibration_probe":
                self._calibration_probe_actual_delta += actual_stage_delta
                self._calibration_capture_pending = True
            elif move_kind == "calibration_return":
                self._reference_frame = None
                self._latest_frame = None
                self._calibration_capture_pending = False
                self.status_message.emit(
                    "[DRIFT] Stage response calibration complete: "
                    f"{self._pixels_per_stage_unit:+.4f} "
                    "image pixels per stage X unit."
                )
            elif move_kind == "correction":
                self._session_stage_offset += actual_stage_delta
                self._verify_shift_magnitude = pending_shift_magnitude
                self._verify_shift_x = pending_shift_x
                self._verify_stage_delta = actual_stage_delta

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
                    or self._awaiting_move
                    or self._latest_frame is None
                ):
                    self._condition.wait()

                if not self._running:
                    return

                frame, marker = self._latest_frame
                self._latest_frame = None
                reference = self._reference_frame

            if reference is None:
                with self._condition:
                    if self._active:
                        self._reference_frame = frame
                self.status_message.emit(
                    "[DRIFT] Lateral reference frame locked."
                )
                if self._pixels_per_stage_unit is None:
                    self._request_stage_move(
                        "calibration_probe",
                        int(self._calibration_probe_units),
                    )
                continue

            try:
                estimate = estimate_translation(reference, frame)
            except Exception as exc:
                self._emit_status_throttled(
                    f"[DRIFT] Registration failed: {exc}"
                )
                continue

            shift_x = float(estimate["shift_x_pixels"])
            shift_y = float(estimate["shift_y_pixels"])
            confidence = float(estimate["confidence"])
            if confidence < self.minimum_confidence:
                self._emit_status_throttled(
                    f"[DRIFT] Tracking confidence too low ({confidence:.3f}); "
                    "stage was not moved."
                )
                continue

            with self._condition:
                calibration_capture_pending = self._calibration_capture_pending
                calibration_probe_actual_delta = (
                    self._calibration_probe_actual_delta
                )
            if calibration_capture_pending:
                if (
                    calibration_probe_actual_delta == 0
                ):
                    with self._condition:
                        self._active = False
                    self.status_message.emit(
                        "[DRIFT SAFETY] Stage calibration failed because no "
                        "actual X movement was measured."
                    )
                    continue

                pixels_per_stage_unit = (
                    shift_x / float(calibration_probe_actual_delta)
                )
                if abs(shift_x) < 3.0 or abs(pixels_per_stage_unit) < 0.01:
                    current_probe = abs(int(calibration_probe_actual_delta))
                    if current_probe >= self._calibration_max_probe_units:
                        with self._condition:
                            self._active = False
                        self.status_message.emit(
                            "[DRIFT SAFETY] Stage calibration failed because "
                            "the maximum probe produced too little image motion."
                        )
                        continue

                    additional_probe = min(
                        current_probe,
                        self._calibration_max_probe_units - current_probe,
                    )
                    additional_probe = max(1, int(additional_probe))
                    additional_probe *= (
                        1 if calibration_probe_actual_delta > 0 else -1
                    )
                    with self._condition:
                        self._calibration_capture_pending = False
                    self.status_message.emit(
                        f"[DRIFT] Calibration image motion was only "
                        f"{shift_x:+.2f}px; expanding the probe."
                    )
                    self._request_stage_move(
                        "calibration_probe",
                        additional_probe,
                        shift_x=shift_x,
                        shift_y=shift_y,
                        confidence=confidence,
                    )
                    continue

                with self._condition:
                    self._pixels_per_stage_unit = float(
                        pixels_per_stage_unit
                    )
                    self._calibration_capture_pending = False
                self.status_message.emit(
                    f"[DRIFT] Calibration probe: stage dX="
                    f"{int(calibration_probe_actual_delta):+d} produced image "
                    f"dX={shift_x:+.2f}px."
                )
                self._request_stage_move(
                    "calibration_return",
                    -int(calibration_probe_actual_delta),
                    shift_x=shift_x,
                    shift_y=shift_y,
                    confidence=confidence,
                )
                continue

            with self._condition:
                verify_shift_magnitude = self._verify_shift_magnitude
                verify_shift_x = self._verify_shift_x
                verify_stage_delta = self._verify_stage_delta
                self._verify_shift_magnitude = None
                self._verify_shift_x = None
                self._verify_stage_delta = 0
            if verify_shift_magnitude is not None:
                current_magnitude = abs(shift_x)
                divergence_limit = max(
                    float(verify_shift_magnitude) * 1.6,
                    float(verify_shift_magnitude) + self.deadband_pixels * 2.0,
                )
                measured_response = None
                if verify_shift_x is not None and verify_stage_delta != 0:
                    with self._condition:
                        prior_response = self._pixels_per_stage_unit
                    refined_response, measured_response = (
                        refine_stage_response_from_correction(
                            verify_shift_x,
                            shift_x,
                            verify_stage_delta,
                            prior_response,
                        )
                    )
                    if measured_response is not None:
                        with self._condition:
                            self._pixels_per_stage_unit = refined_response
                if current_magnitude > divergence_limit:
                    if measured_response is None:
                        with self._condition:
                            self._active = False
                        self.status_message.emit(
                            "[DRIFT SAFETY] Compensation was stopped because "
                            "the image error increased and no reliable stage "
                            "response could be measured."
                        )
                        continue
                    self.status_message.emit(
                        "[DRIFT] Correction response disagreed with the "
                        "startup calibration; updated response to "
                        f"{refined_response:+.4f} image pixels per stage X "
                        "unit and continuing closed-loop correction."
                    )

            pixels_per_stage_unit = self._pixels_per_stage_unit
            if pixels_per_stage_unit is None:
                continue

            stage_delta = compute_stage_x_correction_from_response(
                shift_x,
                pixels_per_stage_unit,
                deadband_pixels=self.deadband_pixels,
                max_correction_stage_units=self.max_correction_stage_units,
            )
            if stage_delta == 0:
                continue

            now = time.monotonic()
            if (
                now - self._last_correction_time
                < self.minimum_correction_interval_s
            ):
                continue

            with self._condition:
                remaining_positive = int(
                    round(
                        self.max_session_offset_stage_units
                        - self._session_stage_offset
                    )
                )
                remaining_negative = int(
                    round(
                        -self.max_session_offset_stage_units
                        - self._session_stage_offset
                    )
                )
                stage_delta = max(
                    remaining_negative,
                    min(remaining_positive, int(stage_delta)),
                )
                if stage_delta == 0:
                    self._emit_status_throttled(
                        "[DRIFT] Session stage travel limit reached; "
                        "compensation paused."
                    )
                    continue
                self._pending_stage_delta = int(stage_delta)
                self._pending_move_kind = "correction"
                self._pending_shift_x = float(shift_x)
                self._pending_shift_magnitude = abs(shift_x)
                self._awaiting_move = True
                self._last_correction_time = now

            self.stage_move_requested.emit(
                "correction",
                int(stage_delta),
                shift_x,
                shift_y,
                confidence,
            )

    def _request_stage_move(
        self,
        move_kind,
        stage_delta,
        *,
        shift_x=0.0,
        shift_y=0.0,
        confidence=1.0,
    ):
        with self._condition:
            if (
                not self._active
                or self._suspended
                or self._awaiting_move
            ):
                return False
            self._pending_move_kind = str(move_kind)
            self._pending_stage_delta = int(stage_delta)
            self._pending_shift_x = (
                float(shift_x)
                if move_kind == "correction"
                else None
            )
            self._pending_shift_magnitude = (
                abs(float(shift_x))
                if move_kind == "correction"
                else None
            )
            self._awaiting_move = True

        self.stage_move_requested.emit(
            str(move_kind),
            int(stage_delta),
            float(shift_x),
            float(shift_y),
            float(confidence),
        )
        return True

    def _emit_status_throttled(self, message):
        now = time.monotonic()
        if now - self._last_status_time < 5.0:
            return
        self._last_status_time = now
        self.status_message.emit(str(message))
