"""
Temperature-guided autofocus timing for thermal-ramp experiments.

This prototype estimates accumulated focus drift from Zone 2 temperature
changes. It never commands objective Z directly; it only requests an
image-verified autofocus when the expected drift becomes significant.
"""

import time


class TemperatureFocusGuide:
    """Request proactive autofocus from phase-aware temperature movement."""

    def __init__(
        self,
        *,
        heating_z_units_per_c=25.0,
        cooling_z_units_per_c=20.0,
        trigger_z_units=1500.0,
        phase_deadband_c=0.4,
        phase_reversal_c=3.0,
        minimum_request_interval_s=30.0,
    ):
        self.heating_z_units_per_c = float(heating_z_units_per_c)
        self.cooling_z_units_per_c = float(cooling_z_units_per_c)
        self.trigger_z_units = float(trigger_z_units)
        self.phase_deadband_c = float(phase_deadband_c)
        self.phase_reversal_c = float(phase_reversal_c)
        self.minimum_request_interval_s = float(minimum_request_interval_s)
        if self.heating_z_units_per_c <= 0.0:
            raise ValueError("heating_z_units_per_c must be positive.")
        if self.cooling_z_units_per_c <= 0.0:
            raise ValueError("cooling_z_units_per_c must be positive.")
        if self.trigger_z_units <= 0.0:
            raise ValueError("trigger_z_units must be positive.")
        self.reset()

    def reset(self, temperature_c=None):
        self._last_temperature_c = (
            None if temperature_c is None else float(temperature_c)
        )
        self._phase = None
        self._opposite_motion_c = 0.0
        self._accumulated_z_units = 0.0
        self._request_pending = False
        self._last_request_time = float("-inf")

    def observe(self, temperature_c, now=None):
        temperature_c = float(temperature_c)
        now = time.monotonic() if now is None else float(now)
        if self._last_temperature_c is None:
            self._last_temperature_c = temperature_c
            return None

        delta_c = temperature_c - self._last_temperature_c
        self._last_temperature_c = temperature_c
        if abs(delta_c) < self.phase_deadband_c:
            return None

        observed_phase = "heating" if delta_c > 0.0 else "cooling"
        if self._phase is None:
            self._phase = observed_phase
        elif observed_phase != self._phase:
            self._opposite_motion_c += abs(delta_c)
            if self._opposite_motion_c < self.phase_reversal_c:
                return None
            self._phase = observed_phase
            self._opposite_motion_c = 0.0
            self._accumulated_z_units = 0.0
        else:
            self._opposite_motion_c = 0.0

        sensitivity = (
            self.heating_z_units_per_c
            if self._phase == "heating"
            else self.cooling_z_units_per_c
        )
        self._accumulated_z_units += abs(delta_c) * sensitivity
        if self._request_pending:
            return None
        if self._accumulated_z_units < self.trigger_z_units:
            return None
        if now - self._last_request_time < self.minimum_request_interval_s:
            return None
        return {
            "phase": self._phase,
            "temperature_c": temperature_c,
            "expected_shift_z_units": float(self._accumulated_z_units),
        }

    def mark_requested(self, now=None):
        now = time.monotonic() if now is None else float(now)
        self._request_pending = True
        self._last_request_time = now

    def autofocus_finished(self, temperature_c=None):
        if temperature_c is not None:
            self._last_temperature_c = float(temperature_c)
        self._accumulated_z_units = 0.0
        self._request_pending = False

    def autofocus_failed(self):
        self._request_pending = False

    @property
    def accumulated_z_units(self):
        return float(self._accumulated_z_units)
