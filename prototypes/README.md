# Thermal-drift autofocus prototype

`thermal_drift_autofocus.py` is intentionally outside the installable
`autocvd` package.

The prototype differs from the existing center-crop autofocus by scoring a
grid of image tiles and aggregating the strongest quarter. This allows useful
sample detail to move left or right during heating and cooling without leaving
the autofocus region.

The search is optimized for repeated ramp corrections. It remembers the last
successful Z direction per objective, tests that direction first, walks only
while focus improves, caches scores within a run, and uses one fresh frame per
position by default.

Current integration points:

- The GUI autofocus worker calls `autofocus_thermal_drift`.
- Recipe step-start and ramp autofocus requests use that same GUI worker.
- Active temperature ramps request fallback autofocus every 120 seconds.

Primary tuning parameters are `z_step_size`, `min_step_size`,
`frames_per_position`, and `max_coarse_moves`.

## Focus maintenance

`focus_maintenance.py` samples sharpness once per second during recipe runs.
It requests a shorter local autofocus only after three consecutive samples
fall below 62 percent of a slowly updated healthy baseline. The monitor is
paused during autofocus and stage movement. An autofocus result updates the
trusted baseline only when the search either returns close to that baseline or
clearly improves on its starting score. A weak quick result keeps the previous
baseline and triggers one full verification search without waiting for the
normal cooldown.

The existing step-start and 120-second ramp autofocus requests remain as the
full-search fallback. The focus monitor does not command X or Y stage motion.

## Temperature focus guidance

`temperature_focus_guidance.py` uses the measured Zone 2 temperature change
to estimate accumulated thermal focus drift. Run 19 indicates approximately
25 objective-Z units per degree C during heating, but absolute Z differs
between samples and the cooling path has strong hysteresis. The guide
therefore never moves Z to a hardcoded temperature target. Instead it requests
an image-verified autofocus after about 15 microns of predicted drift. Every
successful autofocus reanchors the estimate at the current temperature.

## Lateral drift compensation

At recipe start the tracker uses the objective's calibrated pixels-per-micron
value as the initial signed X-stage response. This lets correction and
autofocus begin immediately even when a new sample does not provide a reliable
startup probe image.

The tracker runs at a low rate, ignores small shifts, rejects low-confidence
registration, clamps each correction, and limits total session offset. Drift
moves require the exact requested integer position and are paused while
autofocus or another stage move is active.

Each completed X correction also measures the real image response. If it
disagrees with the startup calibration, the signed pixels-per-stage-unit value
is updated and closed-loop correction continues instead of stopping after one
contradictory move.
