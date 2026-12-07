import unittest

from prototypes.temperature_focus_guidance import TemperatureFocusGuide


class TemperatureFocusGuideTests(unittest.TestCase):
    def test_heating_requests_after_predicted_shift_threshold(self):
        guide = TemperatureFocusGuide(
            heating_z_units_per_c=25.0,
            trigger_z_units=1500.0,
            phase_deadband_c=0.0,
        )
        guide.reset(300.0)

        self.assertIsNone(guide.observe(350.0, now=10.0))
        result = guide.observe(360.0, now=11.0)

        self.assertEqual(result["phase"], "heating")
        self.assertAlmostEqual(result["expected_shift_z_units"], 1500.0)

    def test_successful_autofocus_reanchors_accumulated_shift(self):
        guide = TemperatureFocusGuide(
            heating_z_units_per_c=25.0,
            trigger_z_units=1000.0,
            phase_deadband_c=0.0,
        )
        guide.reset(300.0)
        self.assertIsNotNone(guide.observe(340.0, now=10.0))
        guide.mark_requested(now=10.0)
        guide.autofocus_finished(340.0)

        self.assertEqual(guide.accumulated_z_units, 0.0)
        self.assertIsNone(guide.observe(360.0, now=50.0))

    def test_phase_change_restarts_estimate_for_hysteresis(self):
        guide = TemperatureFocusGuide(
            heating_z_units_per_c=25.0,
            cooling_z_units_per_c=20.0,
            trigger_z_units=1000.0,
            phase_deadband_c=0.0,
            phase_reversal_c=3.0,
        )
        guide.reset(700.0)
        guide.observe(720.0, now=1.0)

        self.assertIsNone(guide.observe(719.0, now=2.0))
        self.assertAlmostEqual(guide.accumulated_z_units, 500.0)
        self.assertIsNone(guide.observe(717.0, now=3.0))
        self.assertAlmostEqual(guide.accumulated_z_units, 40.0)

    def test_small_temperature_noise_does_not_reverse_phase(self):
        guide = TemperatureFocusGuide(
            trigger_z_units=1000.0,
            phase_deadband_c=0.0,
            phase_reversal_c=3.0,
        )
        guide.reset(300.0)
        guide.observe(310.0, now=1.0)
        guide.observe(309.0, now=2.0)
        guide.observe(310.0, now=3.0)

        self.assertAlmostEqual(guide.accumulated_z_units, 275.0)

    def test_failed_request_can_be_requested_again(self):
        guide = TemperatureFocusGuide(
            heating_z_units_per_c=25.0,
            trigger_z_units=1000.0,
            phase_deadband_c=0.0,
            minimum_request_interval_s=0.0,
        )
        guide.reset(300.0)
        self.assertIsNotNone(guide.observe(340.0, now=1.0))
        guide.mark_requested(now=1.0)
        guide.autofocus_failed()

        self.assertIsNotNone(guide.observe(341.0, now=2.0))


if __name__ == "__main__":
    unittest.main()
