import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from prototypes import thermal_drift_autofocus as autofocus_prototype
from prototypes.thermal_drift_autofocus import measure_drift_tolerant_focus


def _synthetic_sample(seed=7):
    rng = np.random.default_rng(seed)
    image = np.full((320, 480), 190.0, dtype=np.float32)

    for _ in range(90):
        y = int(rng.integers(35, image.shape[0] - 35))
        x = int(rng.integers(45, image.shape[1] - 45))
        radius = int(rng.integers(2, 7))
        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        mask = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
        image[mask] -= float(rng.uniform(45.0, 130.0))

    image += rng.normal(0.0, 0.8, image.shape)
    return np.clip(image, 0.0, 255.0)


class DriftTolerantFocusMetricTests(unittest.TestCase):
    def setUp(self):
        autofocus_prototype.reset_focus_history()

    def test_sharp_frame_beats_blurred_frame_after_horizontal_drift(self):
        sample = _synthetic_sample()
        shifted_sharp = shift(sample, shift=(0, 105), order=1, mode="constant", cval=190.0)
        shifted_blurred = gaussian_filter(shifted_sharp, sigma=3.5)

        sharp_score = measure_drift_tolerant_focus(shifted_sharp)["score"]
        blurred_score = measure_drift_tolerant_focus(shifted_blurred)["score"]

        self.assertGreater(sharp_score, blurred_score * 2.0)

    def test_score_remains_stable_for_left_and_right_motion(self):
        sample = _synthetic_sample()
        scores = [
            measure_drift_tolerant_focus(
                shift(sample, shift=(0, offset), order=1, mode="constant", cval=190.0)
            )["score"]
            for offset in (-110, 0, 110)
        ]

        self.assertGreater(min(scores), max(scores) * 0.55)

    def test_search_reaches_best_focus_after_horizontal_motion(self):
        state = {"z": 10000, "marker": 0}
        best_z = 12000
        sample = shift(
            _synthetic_sample(),
            shift=(0, 95),
            order=1,
            mode="constant",
            cval=190.0,
        )

        def frame_getter():
            state["marker"] += 1
            blur_sigma = 0.45 + abs(state["z"] - best_z) / 900.0
            return gaussian_filter(sample, sigma=blur_sigma), state["marker"]

        def move_z_absolute(target_z):
            state["z"] = int(target_z)

        with (
            patch.object(
                autofocus_prototype.olympus_microscope,
                "get_z_position",
                side_effect=lambda: state["z"],
            ),
            patch.object(
                autofocus_prototype.olympus_microscope,
                "move_z_absolute",
                side_effect=move_z_absolute,
            ),
            patch.object(
                autofocus_prototype.olympus_microscope,
                "wait_for_z_position",
                side_effect=lambda target_z, timeout_s=15.0: state["z"],
            ),
        ):
            result = autofocus_prototype.autofocus_thermal_drift(
                1000,
                frame_getter=frame_getter,
                min_step_size=250,
                max_iterations=4,
                settle_s=0.0,
                frames_per_position=1,
                emit_diagnostics=False,
            )

        self.assertLessEqual(abs(result - best_z), 250)
        self.assertLessEqual(state["marker"], 8)

    def test_search_walks_farther_only_while_focus_improves(self):
        state = {"z": 10000, "marker": 0}
        best_z = 15000
        sample = _synthetic_sample(seed=11)

        def frame_getter():
            state["marker"] += 1
            blur_sigma = 0.45 + abs(state["z"] - best_z) / 900.0
            return gaussian_filter(sample, sigma=blur_sigma), state["marker"]

        def move_z_absolute(target_z):
            state["z"] = int(target_z)

        with (
            patch.object(
                autofocus_prototype.olympus_microscope,
                "get_z_position",
                side_effect=lambda: state["z"],
            ),
            patch.object(
                autofocus_prototype.olympus_microscope,
                "move_z_absolute",
                side_effect=move_z_absolute,
            ),
            patch.object(
                autofocus_prototype.olympus_microscope,
                "wait_for_z_position",
                side_effect=lambda target_z, timeout_s=15.0: state["z"],
            ),
        ):
            result = autofocus_prototype.autofocus_thermal_drift(
                1000,
                frame_getter=frame_getter,
                min_step_size=250,
                max_iterations=4,
                settle_s=0.0,
                frames_per_position=1,
                max_coarse_moves=6,
                emit_diagnostics=False,
            )

        self.assertLessEqual(abs(result - best_z), 250)
        self.assertLessEqual(state["marker"], 11)

    def test_next_run_probes_the_last_successful_direction_first(self):
        state = {"z": 10000, "marker": 0, "moves": []}
        sample = _synthetic_sample(seed=13)

        def run_search(best_z):
            state["marker"] = 0
            state["moves"] = []

            def frame_getter():
                state["marker"] += 1
                blur_sigma = 0.45 + abs(state["z"] - best_z) / 900.0
                return gaussian_filter(sample, sigma=blur_sigma), state["marker"]

            def move_z_absolute(target_z):
                state["z"] = int(target_z)
                state["moves"].append(int(target_z))

            with (
                patch.object(
                    autofocus_prototype.olympus_microscope,
                    "get_z_position",
                    side_effect=lambda: state["z"],
                ),
                patch.object(
                    autofocus_prototype.olympus_microscope,
                    "move_z_absolute",
                    side_effect=move_z_absolute,
                ),
                patch.object(
                    autofocus_prototype.olympus_microscope,
                    "wait_for_z_position",
                    side_effect=lambda target_z, timeout_s=15.0: state["z"],
                ),
            ):
                return autofocus_prototype.autofocus_thermal_drift(
                    1000,
                    frame_getter=frame_getter,
                    min_step_size=250,
                    max_iterations=3,
                    settle_s=0.0,
                    frames_per_position=1,
                    state_key="objective-6",
                    emit_diagnostics=False,
                )

        first_result = run_search(8000)
        self.assertLessEqual(abs(first_result - 8000), 250)

        second_start = state["z"]
        second_result = run_search(7000)

        self.assertTrue(state["moves"])
        self.assertLess(state["moves"][0], second_start)
        self.assertLessEqual(abs(second_result - 7000), 250)


if __name__ == "__main__":
    unittest.main()
