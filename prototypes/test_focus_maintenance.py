import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from autocvd.gui.app import App, AutofocusThread
from prototypes.focus_maintenance import (
    FocusMaintenanceThread,
    SustainedFocusDropDetector,
)


class SustainedFocusDropDetectorTests(unittest.TestCase):
    def test_requires_a_sustained_drop(self):
        detector = SustainedFocusDropDetector(
            warmup_samples=3,
            trigger_ratio=0.62,
            required_low_samples=3,
        )
        for score in (10.0, 10.2, 9.8):
            self.assertIsNone(detector.observe(score))

        self.assertIsNone(detector.observe(5.0))
        self.assertIsNone(detector.observe(5.5))
        result = detector.observe(5.8)

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["baseline"], 10.0)
        self.assertLess(result["ratio"], 0.62)

    def test_single_bad_frame_does_not_trigger(self):
        detector = SustainedFocusDropDetector(
            warmup_samples=3,
            trigger_ratio=0.62,
            required_low_samples=3,
        )
        for score in (10.0, 10.0, 10.0):
            detector.observe(score)

        self.assertIsNone(detector.observe(4.0))
        self.assertIsNone(detector.observe(9.0))
        self.assertIsNone(detector.observe(4.0))
        self.assertIsNone(detector.observe(4.0))

    def test_reset_requires_a_new_warmup(self):
        detector = SustainedFocusDropDetector(
            warmup_samples=2,
            trigger_ratio=0.62,
            required_low_samples=2,
        )
        detector.observe(10.0)
        detector.observe(10.0)
        detector.reset()

        self.assertIsNone(detector.observe(4.0))
        self.assertIsNone(detector.observe(4.0))
        self.assertIsNone(detector.observe(2.0))
        result = detector.observe(2.0)

        self.assertIsNotNone(result)

    def test_clear_autofocus_improvement_can_rebase_for_real_sample(self):
        detector = SustainedFocusDropDetector(warmup_samples=3)
        for score in (10.0, 10.2, 9.8):
            detector.observe(score)

        accepted = detector.accept_autofocus_result(
            start_score=3.0,
            best_score=5.0,
        )

        self.assertTrue(accepted)
        self.assertAlmostEqual(detector.baseline, 5.0)

    def test_weak_autofocus_result_preserves_trusted_baseline(self):
        detector = SustainedFocusDropDetector(warmup_samples=3)
        for score in (10.0, 10.2, 9.8):
            detector.observe(score)

        accepted = detector.accept_autofocus_result(
            start_score=4.0,
            best_score=4.2,
        )

        self.assertFalse(accepted)
        self.assertAlmostEqual(detector.baseline, 10.0)

    def test_autofocus_thread_forwards_quick_search_options(self):
        with patch(
            "autocvd.gui.app.autofocus_thermal_drift",
            return_value={
                "z": 12345,
                "start_score": 1.0,
                "best_score": 2.0,
            },
        ) as autofocus_mock:
            thread = AutofocusThread(
                1000,
                frame_getter="frame-getter",
                state_key=6,
                autofocus_options={
                    "min_step_size": 250,
                    "max_iterations": 3,
                    "max_coarse_moves": 3,
                },
            )
            thread.run()

        autofocus_mock.assert_called_once_with(
            1000,
            frame_getter="frame-getter",
            state_key=6,
            return_details=True,
            min_step_size=250,
            max_iterations=3,
            max_coarse_moves=3,
        )
        self.assertEqual(thread.result_details["best_score"], 2.0)

    def test_weak_quick_result_arms_one_full_retry(self):
        worker = FocusMaintenanceThread()
        worker.detector.baseline = 10.0
        worker.autofocus_started()
        worker.autofocus_finished(
            start_score=4.0,
            best_score=4.2,
            allow_fast_retry=True,
        )

        self.assertTrue(worker._fast_retry_armed)
        self.assertAlmostEqual(worker.detector.baseline, 10.0)

    def test_focus_retry_uses_full_search(self):
        worker = Mock()
        worker.consume_fast_retry_request.return_value = True
        app = SimpleNamespace(
            _focus_maintenance_active=True,
            _schedule_running_active=True,
            _microscope_control_enabled=True,
            _autofocus_running=False,
            _stage_move_running=False,
            _focus_maintenance_worker=worker,
            _lateral_drift_calibration_pending=lambda: False,
            _get_current_autofocus_step_size=lambda: 2000,
            _start_autofocus_request=Mock(),
        )

        App.on_focus_maintenance_requested(app, 4.0, 10.0, 0.4)

        request = app._start_autofocus_request.call_args.args[0]
        self.assertEqual(request["source"], "focus_maintenance_retry")
        self.assertEqual(request["z_step_size"], 2000)
        self.assertEqual(request["autofocus_options"]["max_coarse_moves"], 6)
        self.assertEqual(request["autofocus_options"]["frames_per_position"], 2)


if __name__ == "__main__":
    unittest.main()
