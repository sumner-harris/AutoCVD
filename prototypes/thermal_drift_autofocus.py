"""
Prototype autofocus for samples that move laterally during thermal ramps.

This module intentionally lives outside the ``autocvd`` package. The GUI can
exercise it while the existing package autofocus remains unchanged.
"""

import time

import numpy as np
from scipy.ndimage import gaussian_filter

from autocvd.core.autofocus import (
    _hill_as_gray_float32,
    _hill_make_live_stream_capture,
    _hill_make_toupcam_capture,
)
from autocvd.instruments import olympus_microscope


_FOCUS_HISTORY = {}


def _trim_and_downsample(gray, max_dimension=700):
    height, width = gray.shape
    if height >= 40 and width >= 40:
        border_y = max(2, int(height * 0.05))
        border_x = max(2, int(width * 0.05))
        gray = gray[border_y:height - border_y, border_x:width - border_x]

    stride = max(1, int(np.ceil(max(gray.shape) / float(max_dimension))))
    if stride > 1:
        gray = gray[::stride, ::stride]
    return gray


def _tile_slices(length, count):
    edges = np.linspace(0, int(length), int(count) + 1, dtype=int)
    return [
        slice(int(edges[index]), int(edges[index + 1]))
        for index in range(int(count))
        if int(edges[index + 1]) - int(edges[index]) >= 8
    ]


def measure_drift_tolerant_focus(frame, tile_rows=4, tile_columns=6):
    """
    Return a focus score that does not assume the sample stays in the center.

    The frame is divided into tiles and only the strongest useful tiles are
    aggregated. A sample may therefore move left or right without being
    replaced by an empty central crop in the autofocus calculation.
    """
    gray = _trim_and_downsample(_hill_as_gray_float32(frame))
    if gray.ndim != 2 or min(gray.shape) < 16:
        raise ValueError("Autofocus frame is too small for drift-tolerant scoring.")

    low = float(np.percentile(gray, 1.0))
    high = float(np.percentile(gray, 99.0))
    intensity_range = max(high - low, 1.0)
    normalized = np.clip((gray - low) / intensity_range, 0.0, 1.0)

    background = gaussian_filter(normalized, sigma=4.0, mode="nearest")
    highpass = normalized - background
    grad_y, grad_x = np.gradient(highpass)
    edge_energy = grad_x * grad_x + grad_y * grad_y
    dark_detail = np.clip(background - normalized, 0.0, None)

    row_slices = _tile_slices(normalized.shape[0], tile_rows)
    column_slices = _tile_slices(normalized.shape[1], tile_columns)
    tile_scores = []

    for row_slice in row_slices:
        for column_slice in column_slices:
            tile_edges = edge_energy[row_slice, column_slice]
            tile_dark = dark_detail[row_slice, column_slice]
            if tile_edges.size < 64:
                continue

            edge_cutoff = float(np.percentile(tile_edges, 97.5))
            strong_edges = tile_edges[tile_edges >= edge_cutoff]
            edge_score = (
                float(np.mean(strong_edges))
                if strong_edges.size
                else float(np.mean(tile_edges))
            )

            dark_cutoff = float(np.percentile(tile_dark, 97.0))
            strong_dark = tile_dark[tile_dark >= dark_cutoff]
            dark_score = (
                float(np.mean(strong_dark * strong_dark))
                if strong_dark.size
                else float(np.mean(tile_dark * tile_dark))
            )

            tile_scores.append(edge_score + 0.20 * dark_score)

    if not tile_scores:
        raise ValueError("No usable image tiles were available for autofocus.")

    sorted_scores = np.sort(np.asarray(tile_scores, dtype=float))
    useful_count = max(2, int(np.ceil(sorted_scores.size * 0.25)))
    useful_scores = sorted_scores[-useful_count:]

    # The median of the best quarter is stable when the sample crosses tile
    # boundaries and prevents one fixed hot pixel or border from winning.
    score = float(np.median(useful_scores))
    return {
        "score": score,
        "best_tile": float(sorted_scores[-1]),
        "useful_tile_median": score,
        "tile_count": int(sorted_scores.size),
    }


def _median_measurement(samples):
    if not samples:
        raise ValueError("At least one autofocus sample is required.")
    return {
        "score": float(np.median([sample["score"] for sample in samples])),
        "best_tile": float(np.median([sample["best_tile"] for sample in samples])),
        "useful_tile_median": float(
            np.median([sample["useful_tile_median"] for sample in samples])
        ),
        "tile_count": int(round(np.median([sample["tile_count"] for sample in samples]))),
    }


def _prefer_candidate(candidate, reference, center_z, relative_tolerance=0.015):
    scale = max(abs(candidate["score"]), abs(reference["score"]), 1e-12)
    tolerance = scale * float(relative_tolerance)
    score_delta = float(candidate["score"] - reference["score"])

    if score_delta > tolerance:
        return candidate
    if score_delta < -tolerance:
        return reference

    candidate_distance = abs(int(candidate["z"]) - int(center_z))
    reference_distance = abs(int(reference["z"]) - int(center_z))
    if candidate_distance < reference_distance:
        return candidate
    if reference_distance < candidate_distance:
        return reference
    return candidate if candidate["score"] >= reference["score"] else reference


def _is_better(candidate, reference):
    if int(candidate["z"]) == int(reference["z"]):
        return False
    preferred = _prefer_candidate(
        candidate,
        reference,
        center_z=int(reference["z"]),
    )
    return int(preferred["z"]) == int(candidate["z"])


def _direction_from_delta(delta, fallback=1):
    if int(delta) > 0:
        return 1
    if int(delta) < 0:
        return -1
    return 1 if int(fallback) >= 0 else -1


def reset_focus_history(state_key=None):
    """Clear remembered search direction for one objective or for all calls."""
    if state_key is None:
        _FOCUS_HISTORY.clear()
    else:
        _FOCUS_HISTORY.pop(state_key, None)


def autofocus_thermal_drift(
    z_step_size,
    frame_getter=None,
    min_step_size=None,
    max_iterations=4,
    settle_s=0.02,
    camera_timeout_s=1.0,
    microscope_timeout_s=15.0,
    frames_per_position=1,
    max_coarse_moves=6,
    state_key=None,
    emit_diagnostics=True,
    diagnostic_prefix="[THERMAL AUTOFOCUS]",
    return_details=False,
):
    """
    Find the best Z while tolerating left/right sample drift.

    The search tests the most recently successful direction first, walks only
    while focus improves, and then performs a small local refinement. Unlike
    the package autofocus, its image score follows useful detail across the
    frame instead of measuring only a fixed central crop.
    """
    z_step_size = int(z_step_size)
    if z_step_size <= 0:
        raise ValueError("z_step_size must be a positive integer.")

    if min_step_size is None:
        min_step_size = max(1, z_step_size // 8)
    min_step_size = int(min_step_size)
    if min_step_size <= 0:
        raise ValueError("min_step_size must be a positive integer.")

    max_iterations = int(max_iterations)
    frames_per_position = int(frames_per_position)
    max_coarse_moves = int(max_coarse_moves)
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if frames_per_position < 1:
        raise ValueError("frames_per_position must be at least 1.")
    if max_coarse_moves < 1:
        raise ValueError("max_coarse_moves must be at least 1.")

    camera_handle = None
    marker = None
    start_z = int(olympus_microscope.get_z_position())
    current_z = int(start_z)
    history_key = "default" if state_key is None else state_key
    history = _FOCUS_HISTORY.get(history_key, {})
    preferred_direction = _direction_from_delta(
        history.get("direction", 1),
        fallback=1,
    )
    measurements = {}
    measured_frames = 0

    def _diag(message):
        if emit_diagnostics:
            print(f"{diagnostic_prefix} {message}")

    try:
        if frame_getter is not None:
            camera_handle, frame_capture = _hill_make_live_stream_capture(
                frame_getter,
                camera_timeout_s,
            )
        else:
            camera_handle, frame_capture = _hill_make_toupcam_capture(
                camera_timeout_s,
            )

        def _move_to(target_z):
            nonlocal current_z
            target_z = max(0, int(target_z))
            if target_z == current_z:
                return

            _diag(f"Moving Z from {current_z} to {target_z}.")
            olympus_microscope.move_z_absolute(target_z)
            olympus_microscope.wait_for_z_position(
                target_z,
                timeout_s=microscope_timeout_s,
            )
            current_z = target_z
            time.sleep(float(settle_s))

        def _measure_at(target_z):
            nonlocal marker, measured_frames
            target_z = max(0, int(target_z))
            cached = measurements.get(target_z)
            if cached is not None:
                _diag(f"Reusing score at z={target_z}.")
                return dict(cached)

            _move_to(target_z)
            samples = []
            for _ in range(frames_per_position):
                frame, marker = frame_capture(after_marker=marker)
                samples.append(measure_drift_tolerant_focus(frame))
                measured_frames += 1
            measurement = _median_measurement(samples)
            measurement["z"] = int(current_z)
            measurements[int(current_z)] = dict(measurement)
            _diag(
                f"z={current_z}: score={measurement['score']:.6g}, "
                f"best_tile={measurement['best_tile']:.6g}, "
                f"tiles={measurement['tile_count']}"
            )
            return measurement

        _diag(
            f"Starting at z={start_z}, initial_step={z_step_size}, "
            f"min_step={min_step_size}, frames_per_position={frames_per_position}, "
            f"preferred_direction={preferred_direction}."
        )

        best = _measure_at(start_z)
        start_measurement = dict(best)
        coarse_direction = 0

        # Probe the remembered direction first. If it is wrong because the
        # temperature ramp reversed, the opposite side is tested immediately.
        for direction in (preferred_direction, -preferred_direction):
            candidate = _measure_at(start_z + direction * z_step_size)
            if _is_better(candidate, best):
                best = dict(candidate)
                coarse_direction = int(direction)
                break

        # If focus is farther away, continue in the improving direction until
        # the score peaks. This replaces the previous five-position wide scan.
        if coarse_direction:
            coarse_moves = 1
            while coarse_moves < max_coarse_moves:
                candidate = _measure_at(
                    int(best["z"]) + coarse_direction * z_step_size
                )
                if not _is_better(candidate, best):
                    break
                best = dict(candidate)
                coarse_moves += 1

        step = max(min_step_size, z_step_size // 2)
        iteration = 1
        search_direction = coarse_direction or preferred_direction

        while iteration < max_iterations:
            center = dict(best)
            center_z = int(center["z"])
            _diag(
                f"Refinement {iteration}: center={center_z}, step={step}."
            )

            local_best = dict(center)
            for direction in (search_direction, -search_direction):
                candidate = _measure_at(center_z + direction * step)
                local_best = dict(
                    _prefer_candidate(
                        candidate,
                        local_best,
                        center_z=center_z,
                    )
                )

            best = local_best
            moved = int(best["z"]) - center_z
            if moved:
                search_direction = _direction_from_delta(
                    moved,
                    fallback=search_direction,
                )
            iteration += 1

            if step == min_step_size:
                break
            step = max(min_step_size, step // 2)

        _move_to(int(best["z"]))
        actual_z = olympus_microscope.wait_for_z_position(
            int(best["z"]),
            timeout_s=microscope_timeout_s,
        )
        _diag(
            f"Finished at z={actual_z}; selected score={best['score']:.6g}; "
            f"measured_frames={measured_frames}, unique_positions={len(measurements)}."
        )
        result_direction = _direction_from_delta(
            int(actual_z) - start_z,
            fallback=search_direction,
        )
        _FOCUS_HISTORY[history_key] = {
            "z": int(actual_z),
            "score": float(best["score"]),
            "direction": int(result_direction),
        }
        details = {
            "z": int(actual_z),
            "start_z": int(start_z),
            "start_score": float(start_measurement["score"]),
            "best_score": float(best["score"]),
            "measured_frames": int(measured_frames),
            "unique_positions": int(len(measurements)),
        }
        return details if return_details else int(actual_z)

    except Exception:
        _diag(f"Failed; returning to start_z={start_z}.")
        try:
            olympus_microscope.move_z_absolute(start_z)
            olympus_microscope.wait_for_z_position(
                start_z,
                timeout_s=microscope_timeout_s,
            )
        except Exception:
            pass
        raise
    finally:
        if camera_handle is not None:
            try:
                camera_handle.Stop()
            except Exception:
                pass
            try:
                camera_handle.Close()
            except Exception:
                pass
