import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from autocvd.gui.app import App, StageMoveThread
from autocvd.instruments.yudian_comm import RAMP_AUTOFOCUS_INTERVAL_S
from prototypes.lateral_drift_compensation import (
    LateralDriftCompensationThread,
    calibration_probe_stage_units,
    compute_stage_x_correction,
    compute_stage_x_correction_from_response,
    estimate_translation,
    refine_stage_response_from_correction,
)


def _feature_frame(seed=19):
    rng = np.random.default_rng(seed)
    frame = np.full((320, 480), 180.0, dtype=np.float32)
    for _ in range(120):
        x = int(rng.integers(25, frame.shape[1] - 25))
        y = int(rng.integers(25, frame.shape[0] - 25))
        radius = int(rng.integers(2, 8))
        cv2.circle(
            frame,
            (x, y),
            radius,
            float(rng.uniform(25.0, 140.0)),
            thickness=-1,
        )
    return frame


def _translate(frame, dx, dy=0):
    matrix = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
    return cv2.warpAffine(
        frame,
        matrix,
        (frame.shape[1], frame.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=180.0,
    )


class LateralDriftCompensationTests(unittest.TestCase):
    def test_registration_detects_left_and_right_motion(self):
        reference = _feature_frame()

        left = estimate_translation(reference, _translate(reference, -37))
        right = estimate_translation(reference, _translate(reference, 42))

        self.assertAlmostEqual(left["shift_x_pixels"], -37.0, delta=1.0)
        self.assertAlmostEqual(right["shift_x_pixels"], 42.0, delta=1.0)
        self.assertGreater(left["confidence"], 0.15)
        self.assertGreater(right["confidence"], 0.15)

    def test_left_image_motion_requests_right_stage_motion(self):
        correction = compute_stage_x_correction(
            -45.0,
            pixels_per_micron=9.0,
        )
        self.assertEqual(correction, 5)

        corrected_shift = -45.0 + correction * 9.0
        self.assertAlmostEqual(corrected_shift, 0.0, delta=1.0)

    def test_right_image_motion_requests_left_stage_motion(self):
        correction = compute_stage_x_correction(
            45.0,
            pixels_per_micron=9.0,
        )
        self.assertEqual(correction, -5)

    def test_deadband_and_move_limit(self):
        self.assertEqual(
            compute_stage_x_correction(
                8.0,
                pixels_per_micron=2.0,
                deadband_pixels=12.0,
            ),
            0,
        )
        self.assertEqual(
            compute_stage_x_correction(
                -1000.0,
                pixels_per_micron=2.0,
                max_correction_microns=50.0,
            ),
            50,
        )

    def test_measured_stage_response_controls_direction_and_units(self):
        self.assertEqual(
            compute_stage_x_correction_from_response(
                -45.0,
                pixels_per_stage_unit=9.0,
                correction_gain=1.0,
            ),
            5,
        )
        self.assertEqual(
            compute_stage_x_correction_from_response(
                -45.0,
                pixels_per_stage_unit=-9.0,
                correction_gain=1.0,
            ),
            -5,
        )
        self.assertEqual(
            compute_stage_x_correction_from_response(
                -20.0,
                pixels_per_stage_unit=0.05,
                correction_gain=1.0,
            ),
            200,
        )

    def test_measured_response_keeps_a_minimum_one_unit_move(self):
        self.assertEqual(
            compute_stage_x_correction_from_response(
                -13.0,
                pixels_per_stage_unit=25.0,
                deadband_pixels=12.0,
            ),
            1,
        )

    def test_correction_response_recovers_a_wrong_calibration_direction(self):
        refined, measured = refine_stage_response_from_correction(
            previous_shift_x=-20.0,
            current_shift_x=-50.0,
            actual_stage_delta=10,
            prior_pixels_per_stage_unit=3.0,
        )

        self.assertEqual(measured, -3.0)
        self.assertEqual(refined, -3.0)
        self.assertLess(
            compute_stage_x_correction_from_response(
                -50.0,
                refined,
                correction_gain=1.0,
            ),
            0,
        )

    def test_successful_correction_smoothly_refines_stage_response(self):
        refined, measured = refine_stage_response_from_correction(
            previous_shift_x=-50.0,
            current_shift_x=-20.0,
            actual_stage_delta=10,
            prior_pixels_per_stage_unit=2.5,
        )

        self.assertEqual(measured, 3.0)
        self.assertAlmostEqual(refined, 2.6)

    def test_calibration_probe_is_visible_and_bounded(self):
        self.assertEqual(calibration_probe_stage_units(9.0), 3)
        self.assertEqual(calibration_probe_stage_units(22.648), 2)
        self.assertEqual(calibration_probe_stage_units(0.475), 25)

    def test_worker_reports_when_stage_response_is_calibrated(self):
        worker = LateralDriftCompensationThread()
        self.assertFalse(worker.is_calibrated())

        with worker._condition:
            worker._pixels_per_stage_unit = -2.5

        self.assertTrue(worker.is_calibrated())

    def test_initial_stage_response_skips_sample_dependent_calibration(self):
        worker = LateralDriftCompensationThread()

        worker.start_tracking(
            9.1631,
            objective=6,
            resolution=(2592, 1944),
            initial_pixels_per_stage_unit=9.1631,
        )

        self.assertTrue(worker.is_calibrated())
        self.assertAlmostEqual(worker.stage_response(), 9.1631)
        self.assertEqual(
            compute_stage_x_correction_from_response(
                -45.0,
                worker.stage_response(),
                correction_gain=1.0,
            ),
            5,
        )

    def test_initial_stage_response_must_be_nonzero(self):
        worker = LateralDriftCompensationThread()

        with self.assertRaises(ValueError):
            worker.start_tracking(
                9.1631,
                objective=6,
                resolution=(2592, 1944),
                initial_pixels_per_stage_unit=0.0,
            )

    def test_gui_starts_tracking_with_objective_scale_response(self):
        worker = Mock()
        app = SimpleNamespace(
            _lateral_drift_worker=worker,
            _microscope_control_enabled=True,
            _current_objective=6,
            _last_frame=None,
            _lateral_drift_active=False,
            _current_camera_resolution=lambda: (2592, 1944),
        )

        with patch(
            "autocvd.gui.app.olympus_microscope.get_objective_pixel_scale",
            return_value=9.1631,
        ):
            App._start_lateral_drift_compensation(app)

        worker.start_tracking.assert_called_once_with(
            9.1631,
            objective=6,
            resolution=(2592, 1944),
            initial_pixels_per_stage_unit=9.1631,
        )
        self.assertTrue(app._lateral_drift_active)

    def test_startup_uses_saved_focus_for_active_objective(self):
        app = SimpleNamespace(
            _current_objective=6,
            _get_objective_focus_target=Mock(return_value=247119),
        )

        with (
            patch("autocvd.gui.app.olympus_microscope.move_z_absolute") as move_mock,
            patch("autocvd.gui.app.olympus_microscope.wait_for_z_position") as wait_mock,
        ):
            target_z = App._move_microscope_to_default_z(app)

        self.assertEqual(target_z, 247119)
        app._get_objective_focus_target.assert_called_once_with(6)
        move_mock.assert_called_once_with(247119)
        wait_mock.assert_called_once_with(247119)

    def test_recipe_autofocus_waits_for_stage_calibration(self):
        worker = Mock()
        worker.is_calibrated.return_value = False
        request = {"source": "schedule", "step": 1}
        app = SimpleNamespace(
            _schedule_running_active=True,
            _lateral_drift_active=True,
            _lateral_drift_worker=worker,
            _autofocus_running=False,
            _stage_move_running=False,
            _pending_schedule_autofocus=None,
            _schedule_autofocus_reason_text=lambda reason: "step start",
            _build_schedule_autofocus_request=Mock(return_value=request),
            _start_autofocus_request=Mock(),
        )
        app._lateral_drift_calibration_pending = lambda: (
            App._lateral_drift_calibration_pending(app)
        )

        App.on_schedule_autofocus_requested(app, 1, "step_start")

        self.assertEqual(
            app._pending_schedule_autofocus,
            {"step": 1, "reason": "step_start"},
        )
        app._start_autofocus_request.assert_not_called()

        worker.is_calibrated.return_value = True
        App._start_pending_schedule_autofocus_if_any(app)

        app._start_autofocus_request.assert_called_once_with(request)
        self.assertIsNone(app._pending_schedule_autofocus)

    def test_periodic_autofocus_is_a_slow_fallback(self):
        self.assertEqual(RAMP_AUTOFOCUS_INTERVAL_S, 120.0)

    def test_drift_stage_move_requires_exact_integer_target(self):
        thread = StageMoveThread(
            "thermal drift compensation: correction",
            delta_x=1,
            delta_y=0,
            position_tolerance=0,
        )

        with (
            patch("autocvd.gui.app.priorII.set_standard_mode"),
            patch("autocvd.gui.app.priorII.wait_for_stage_idle"),
            patch(
                "autocvd.gui.app.priorII.get_xy_position",
                return_value=(100, 200),
            ),
            patch("autocvd.gui.app.priorII.move_xy_absolute") as move_mock,
            patch(
                "autocvd.gui.app.priorII.wait_for_xy_position",
                return_value=(101, 200),
            ) as wait_mock,
        ):
            thread.run()

        move_mock.assert_called_once_with(101, 200, timeout_s=5.0)
        wait_mock.assert_called_once_with(101, 200, tolerance=0)
        self.assertEqual(thread.start_x, 100)

if __name__ == "__main__":
    unittest.main()
