import threading
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit

from autocvd.instruments import camera_vendor as toupcam
from autocvd.instruments import olympus_microscope


def autofocus(
    z_step_size,
    frame_getter=None,
    num_images=10,
    settle_s=0.02,
    camera_timeout_s=1.0,
    microscope_timeout_s=15.0,
):
    """
    Acquire a 10-image through-focus series in memory, fit contrast curves,
    move the Olympus microscope to the best-focus Z position, and return that
    absolute Z position.

    Parameters
    ----------
    z_step_size : int
        Z step in Olympus position units (hundredths of a micron).
    frame_getter : callable, optional
        Optional callback to reuse an existing live camera stream. It should
        return either:
          - a QImage
          - a numpy array
          - a tuple of (frame, marker)
        where `marker` changes when a newer frame is available.
        If omitted, autofocus opens the first Toupcam directly for capture.
    num_images : int, optional
        Number of through-focus images. Defaults to 10.
    settle_s : float, optional
        Delay after each Z move before grabbing a frame.
    camera_timeout_s : float, optional
        Timeout while waiting for a frame.
    microscope_timeout_s : float, optional
        Timeout while waiting for a Z move.
    """
    z_step_size = int(z_step_size)
    num_images = int(num_images)
    if z_step_size <= 0:
        raise ValueError("z_step_size must be a positive integer.")
    if num_images < 3:
        raise ValueError("num_images must be at least 3.")

    def _classical_contrast(arr):
        mean_val = float(arr.mean())
        if mean_val <= 0.0:
            return 0.0
        return float(arr.std() / mean_val)

    def _laplacian_contrast(arr):
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
            return 0.0
        lap = (
            arr[:-2, 1:-1] + arr[2:, 1:-1] +
            arr[1:-1, :-2] + arr[1:-1, 2:] -
            4.0 * arr[1:-1, 1:-1]
        )
        return float(lap.var())

    def _gaussian(x, A, x0, sigma, C):
        return A * np.exp(-((x - x0) ** 2) / (2.0 * sigma ** 2)) + C

    def _as_gray_float32(frame):
        if frame is None:
            raise ValueError("Frame getter returned None.")

        try:
            from PyQt5 import QtGui
        except Exception:
            QtGui = None

        if QtGui is not None and isinstance(frame, QtGui.QImage):
            qimg = frame.convertToFormat(QtGui.QImage.Format_Grayscale8)
            width = qimg.width()
            height = qimg.height()
            ptr = qimg.bits()
            ptr.setsize(qimg.bytesPerLine() * height)
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape(height, qimg.bytesPerLine())
            return arr[:, :width].astype(np.float32, copy=True)

        if isinstance(frame, np.ndarray):
            arr = np.asarray(frame)
            if arr.ndim == 2:
                return arr.astype(np.float32, copy=True)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr.astype(np.float32, copy=False)
                # Treat the input as BGR/RGB-like; for focus metrics the exact
                # channel order is not critical.
                return 0.114 * arr[..., 0] + 0.587 * arr[..., 1] + 0.299 * arr[..., 2]
            raise ValueError(f"Unsupported numpy frame shape: {arr.shape}")

        if hasattr(frame, "convert"):
            try:
                arr = np.array(frame.convert("L"), dtype=np.float32)
                return arr
            except Exception:
                pass

        raise TypeError(f"Unsupported frame type for autofocus: {type(frame)!r}")

    def _prepare_metric_frame(frame):
        gray = _as_gray_float32(frame)
        # Score on a lightly downsampled frame to reduce per-step CPU cost
        # while keeping enough structure for the focus metrics.
        if gray.shape[0] >= 8 and gray.shape[1] >= 8:
            gray = gray[::2, ::2]
        return gray

    def _fit_peak_position(x_vals, y_vals):
        x_vals = np.asarray(x_vals, dtype=float)
        y_vals = np.asarray(y_vals, dtype=float)
        if x_vals.size != y_vals.size or x_vals.size < 4:
            return None

        if not np.isfinite(y_vals).all():
            return None

        y_max = float(np.max(y_vals))
        y_min = float(np.min(y_vals))
        if y_max <= 0.0 or y_max == y_min:
            return None

        p0 = [
            y_max - y_min,
            float(x_vals[int(np.argmax(y_vals))]),
            max(float(x_vals.max() - x_vals.min()) / 6.0, 1.0),
            y_min,
        ]

        try:
            fit_params, _ = curve_fit(_gaussian, x_vals, y_vals, p0=p0, maxfev=10000)
        except Exception:
            return None

        peak = float(fit_params[1])
        if not np.isfinite(peak):
            return None
        return peak

    def _build_positions(start_z):
        offsets = np.arange(num_images, dtype=int) - (num_images // 2)
        positions = [int(start_z + int(offset) * z_step_size) for offset in offsets]
        if positions and positions[0] < 0:
            shift = -positions[0]
            positions = [int(p + shift) for p in positions]
        return positions

    def _normalize_metric(values):
        vals = np.asarray(values, dtype=float)
        vmax = float(np.max(vals)) if vals.size else 0.0
        if vmax <= 0.0:
            return np.zeros_like(vals, dtype=float)
        return vals / vmax

    def _make_live_stream_capture(getter):
        def _capture(after_marker=None):
            deadline = time.monotonic() + float(camera_timeout_s)
            while time.monotonic() < deadline:
                payload = getter()
                if payload is None:
                    time.sleep(0.02)
                    continue

                marker = None
                frame = payload
                if isinstance(payload, tuple) and len(payload) == 2:
                    frame, marker = payload
                    if after_marker is not None and marker == after_marker:
                        time.sleep(0.02)
                        continue

                return _as_gray_float32(frame), marker if marker is not None else time.monotonic()

            raise TimeoutError("Timed out waiting for autofocus frame from live stream.")

        return None, _capture

    def _make_toupcam_capture():
        devs = toupcam.Toupcam.EnumV2()
        if not devs:
            raise RuntimeError("No Toupcam camera found for autofocus.")

        cam = toupcam.Toupcam.Open(devs[0].id)
        if not cam:
            raise RuntimeError("Failed to open Toupcam camera for autofocus.")

        width, height = cam.get_Size()
        rowlen = toupcam.TDIBWIDTHBYTES(width * 24)
        buf = bytearray(rowlen * height)
        state = {
            "event": threading.Event(),
            "latest": None,
            "counter": 0,
            "error": None,
        }

        def _callback(nEvent, ctx):
            if nEvent != toupcam.TOUPCAM_EVENT_IMAGE:
                return

            try:
                cam.PullImageV2(buf, 24, None)
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(height, rowlen)
                frame = frame[:, : width * 3].reshape(height, width, 3)
                gray = (
                    0.114 * frame[..., 0].astype(np.float32) +
                    0.587 * frame[..., 1].astype(np.float32) +
                    0.299 * frame[..., 2].astype(np.float32)
                )
                ctx["latest"] = gray.copy()
                ctx["counter"] += 1
            except Exception as exc:
                ctx["error"] = exc
            finally:
                ctx["event"].set()

        cam.StartPullModeWithCallback(_callback, state)

        def _capture(after_marker=None):
            deadline = time.monotonic() + float(camera_timeout_s)
            while time.monotonic() < deadline:
                if state["error"] is not None:
                    raise RuntimeError(f"Autofocus camera capture failed: {state['error']}")

                current_marker = state["counter"]
                if state["latest"] is not None and (after_marker is None or current_marker > after_marker):
                    return state["latest"].copy(), current_marker

                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                state["event"].wait(min(0.05, remaining))
                state["event"].clear()

            raise TimeoutError("Timed out waiting for Toupcam autofocus frame.")

        _capture(after_marker=None)
        return cam, _capture

    camera_handle = None
    frame_capture = None

    start_z = olympus_microscope.get_z_position()
    marker = None

    try:
        if frame_getter is not None:
            camera_handle, frame_capture = _make_live_stream_capture(frame_getter)
        else:
            camera_handle, frame_capture = _make_toupcam_capture()

        stage_positions = _build_positions(start_z)

        classical_vals = []
        laplacian_vals = []

        for idx, z_pos in enumerate(stage_positions):
            if idx == 0:
                olympus_microscope.move_z_absolute(z_pos)
            else:
                delta = int(z_pos - stage_positions[idx - 1])
                if delta > 0:
                    olympus_microscope.move_z_near(delta)
                elif delta < 0:
                    olympus_microscope.move_z_far(-delta)

            time.sleep(float(settle_s))
            frame, marker = frame_capture(after_marker=marker)
            metric_frame = _prepare_metric_frame(frame)
            classical_vals.append(_classical_contrast(metric_frame))
            laplacian_vals.append(_laplacian_contrast(metric_frame))

        classical_vals = np.array(classical_vals, dtype=float)
        laplacian_vals = np.array(laplacian_vals, dtype=float)

        x = np.array(stage_positions, dtype=float)
        y_classical = _normalize_metric(classical_vals)
        y_laplacian = _normalize_metric(laplacian_vals)

        order = np.argsort(x)
        x = x[order]
        y_classical = y_classical[order]
        y_laplacian = y_laplacian[order]

        classical_peak = _fit_peak_position(x, y_classical)
        laplacian_peak = _fit_peak_position(x, y_laplacian)

        if classical_peak is not None and laplacian_peak is not None:
            target_stage = 0.5 * (classical_peak + laplacian_peak)
        elif classical_peak is not None:
            target_stage = classical_peak
        elif laplacian_peak is not None:
            target_stage = laplacian_peak
        else:
            combined = y_classical + y_laplacian
            target_stage = float(x[int(np.argmax(combined))])

        target_stage = int(round(target_stage))
        target_stage = max(int(x.min()), min(int(x.max()), target_stage))

        olympus_microscope.move_z_absolute(target_stage)
        olympus_microscope.wait_for_z_position(target_stage, timeout_s=microscope_timeout_s)
        return target_stage

    except Exception:
        try:
            olympus_microscope.move_z_absolute(start_z)
            olympus_microscope.wait_for_z_position(start_z, timeout_s=microscope_timeout_s)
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


def _hill_classical_contrast(arr):
    mean_val = float(arr.mean())
    if mean_val <= 0.0:
        return 0.0
    return float(arr.std() / mean_val)


def _hill_laplacian_contrast(arr):
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] +
        arr[1:-1, :-2] + arr[1:-1, 2:] -
        4.0 * arr[1:-1, 1:-1]
    )
    return float(lap.var())


def _hill_as_gray_float32(frame):
    if frame is None:
        raise ValueError("Frame getter returned None.")

    try:
        from PyQt5 import QtGui
    except Exception:
        QtGui = None

    if QtGui is not None and isinstance(frame, QtGui.QImage):
        qimg = frame.convertToFormat(QtGui.QImage.Format_Grayscale8)
        width = qimg.width()
        height = qimg.height()
        ptr = qimg.bits()
        ptr.setsize(qimg.bytesPerLine() * height)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(height, qimg.bytesPerLine())
        return arr[:, :width].astype(np.float32, copy=True)

    if isinstance(frame, np.ndarray):
        arr = np.asarray(frame)
        if arr.ndim == 2:
            return arr.astype(np.float32, copy=True)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr.astype(np.float32, copy=False)
            return 0.114 * arr[..., 0] + 0.587 * arr[..., 1] + 0.299 * arr[..., 2]
        raise ValueError(f"Unsupported numpy frame shape: {arr.shape}")

    if hasattr(frame, "convert"):
        try:
            return np.array(frame.convert("L"), dtype=np.float32)
        except Exception:
            pass

    raise TypeError(f"Unsupported frame type for autofocus: {type(frame)!r}")


def _hill_prepare_metric_frame(frame):
    gray = _hill_as_gray_float32(frame)
    # Score the central region rather than the full field so peripheral junk,
    # vignetting, or label edges do not dominate autofocus decisions.
    if gray.shape[0] >= 32 and gray.shape[1] >= 32:
        crop_h = max(16, int(gray.shape[0] * 0.5))
        crop_w = max(16, int(gray.shape[1] * 0.5))
        y0 = max(0, (gray.shape[0] - crop_h) // 2)
        x0 = max(0, (gray.shape[1] - crop_w) // 2)
        gray = gray[y0:y0 + crop_h, x0:x0 + crop_w]
    if gray.shape[0] >= 8 and gray.shape[1] >= 8:
        gray = gray[::2, ::2]
    return gray


def _hill_feature_focus_score(arr):
    """
    Focus score for hazy scenes.

    The furnace haze is mostly slow-varying background, while the useful focus
    signal comes from small dark specks and their edges. We remove the local
    background, then score only the strongest edge/detail responses.
    """
    background = gaussian_filter(arr, sigma=6.0, mode="nearest")
    highpass = arr - background

    grad_y, grad_x = np.gradient(highpass)
    edge_energy = grad_x * grad_x + grad_y * grad_y
    if edge_energy.size == 0:
        return 0.0

    edge_threshold = float(np.percentile(edge_energy, 99.0))
    strong_edges = edge_energy[edge_energy >= edge_threshold]
    edge_score = float(np.mean(strong_edges)) if strong_edges.size else float(np.mean(edge_energy))

    dark_detail = np.clip(background - arr, 0.0, None)
    if dark_detail.size == 0:
        dark_score = 0.0
    else:
        dark_threshold = float(np.percentile(dark_detail, 97.5))
        strong_dark = dark_detail[dark_detail >= dark_threshold]
        dark_score = float(np.mean(strong_dark * strong_dark)) if strong_dark.size else float(np.mean(dark_detail * dark_detail))

    return 0.7 * edge_score + 0.3 * dark_score


def _hill_focus_score(feature, classical, laplacian):
    return float(max(feature, 0.0))


def _hill_measure_focus(frame):
    metric_frame = _hill_prepare_metric_frame(frame)
    feature = _hill_feature_focus_score(metric_frame)
    classical = _hill_classical_contrast(metric_frame)
    laplacian = _hill_laplacian_contrast(metric_frame)
    return {
        "feature": feature,
        "classical": classical,
        "laplacian": laplacian,
        "score": _hill_focus_score(feature, classical, laplacian),
    }


def _hill_average_metrics(samples):
    if not samples:
        raise ValueError("At least one autofocus metric sample is required.")

    # Median aggregation makes the focus score less sensitive to one bad frame.
    feature = float(np.median([sample["feature"] for sample in samples]))
    classical = float(np.median([sample["classical"] for sample in samples]))
    laplacian = float(np.median([sample["laplacian"] for sample in samples]))
    return {
        "feature": feature,
        "classical": classical,
        "laplacian": laplacian,
        "score": _hill_focus_score(feature, classical, laplacian),
    }


def _hill_is_better(candidate, reference, score_tol=1e-4):
    lap_tol = float(score_tol)
    if candidate["laplacian"] > reference["laplacian"] + lap_tol:
        return True
    if abs(candidate["laplacian"] - reference["laplacian"]) <= lap_tol:
        return candidate["classical"] > reference["classical"]
    return False


def _hill_laplacian_tolerance(metrics, abs_tol=0.15, rel_tol=0.005):
    return max(float(abs_tol), abs(float(metrics["laplacian"])) * float(rel_tol))


def _hill_classical_tolerance(metrics, abs_tol=5e-5, rel_tol=0.005):
    return max(float(abs_tol), abs(float(metrics["classical"])) * float(rel_tol))


def _hill_feature_tolerance(metrics, abs_tol=0.25, rel_tol=0.01):
    return max(float(abs_tol), abs(float(metrics["feature"])) * float(rel_tol))


def _hill_choose_preferred(candidate, reference, *, reference_z):
    """
    Compare two autofocus candidates with practical tie handling.

    When the focus metrics are essentially tied, prefer the position closest to
    `reference_z` so the algorithm does not drift away from an already-good
    focus due to haze or frame noise.
    """
    feature_tol = max(
        _hill_feature_tolerance(candidate),
        _hill_feature_tolerance(reference),
    )
    lap_tol = max(
        _hill_laplacian_tolerance(candidate),
        _hill_laplacian_tolerance(reference),
    )
    classical_tol = max(
        _hill_classical_tolerance(candidate),
        _hill_classical_tolerance(reference),
    )

    if candidate["feature"] > reference["feature"] + feature_tol:
        return candidate, "feature"
    if reference["feature"] > candidate["feature"] + feature_tol:
        return reference, "feature"

    if candidate["laplacian"] > reference["laplacian"] + lap_tol:
        return candidate, "laplacian"
    if reference["laplacian"] > candidate["laplacian"] + lap_tol:
        return reference, "laplacian"

    if candidate["classical"] > reference["classical"] + classical_tol:
        return candidate, "classical"
    if reference["classical"] > candidate["classical"] + classical_tol:
        return reference, "classical"

    candidate_dist = abs(int(candidate["z"]) - int(reference_z))
    reference_dist = abs(int(reference["z"]) - int(reference_z))
    if candidate_dist < reference_dist:
        return candidate, "distance"
    if reference_dist < candidate_dist:
        return reference, "distance"

    if candidate["laplacian"] >= reference["laplacian"]:
        return candidate, "laplacian_tie"
    return reference, "laplacian_tie"


def _hill_make_live_stream_capture(getter, camera_timeout_s):
    def _capture(after_marker=None):
        deadline = time.monotonic() + float(camera_timeout_s)
        while time.monotonic() < deadline:
            payload = getter()
            if payload is None:
                time.sleep(0.01)
                continue

            marker = None
            frame = payload
            if isinstance(payload, tuple) and len(payload) == 2:
                frame, marker = payload
                if after_marker is not None and marker == after_marker:
                    time.sleep(0.01)
                    continue

            return frame, marker if marker is not None else time.monotonic()

        raise TimeoutError("Timed out waiting for autofocus frame from live stream.")

    return None, _capture


def _hill_make_toupcam_capture(camera_timeout_s):
    devs = toupcam.Toupcam.EnumV2()
    if not devs:
        raise RuntimeError("No Toupcam camera found for autofocus.")

    cam = toupcam.Toupcam.Open(devs[0].id)
    if not cam:
        raise RuntimeError("Failed to open Toupcam camera for autofocus.")

    width, height = cam.get_Size()
    rowlen = toupcam.TDIBWIDTHBYTES(width * 24)
    buf = bytearray(rowlen * height)
    state = {
        "event": threading.Event(),
        "latest": None,
        "counter": 0,
        "error": None,
    }

    def _callback(nEvent, ctx):
        if nEvent != toupcam.TOUPCAM_EVENT_IMAGE:
            return

        try:
            cam.PullImageV2(buf, 24, None)
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(height, rowlen)
            frame = frame[:, : width * 3].reshape(height, width, 3)
            ctx["latest"] = frame.copy()
            ctx["counter"] += 1
        except Exception as exc:
            ctx["error"] = exc
        finally:
            ctx["event"].set()

    cam.StartPullModeWithCallback(_callback, state)

    def _capture(after_marker=None):
        deadline = time.monotonic() + float(camera_timeout_s)
        while time.monotonic() < deadline:
            if state["error"] is not None:
                raise RuntimeError(f"Autofocus camera capture failed: {state['error']}")

            current_marker = state["counter"]
            if state["latest"] is not None and (after_marker is None or current_marker > after_marker):
                return state["latest"].copy(), current_marker

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            state["event"].wait(min(0.05, remaining))
            state["event"].clear()

        raise TimeoutError("Timed out waiting for Toupcam autofocus frame.")

    _capture(after_marker=None)
    return cam, _capture


def autofocus_hill_climb(
    z_step_size,
    frame_getter=None,
    min_step_size=None,
    max_iterations=6,
    settle_s=0.05,
    camera_timeout_s=1.0,
    microscope_timeout_s=15.0,
    frames_per_position=2,
    final_scan_radius_steps=1,
    search_radius_steps=1,
    emit_diagnostics=True,
    diagnostic_prefix="[AUTOFOCUS]",
):
    """
    Autofocus by hill climbing in Z using local focus scores instead of a
    through-focus Gaussian fit.

    Parameters
    ----------
    z_step_size : int
        Initial hill-climb step size in Olympus position units (hundredths of
        a micron).
    frame_getter : callable, optional
        Optional callback to reuse an existing live camera stream. It should
        return either:
          - a QImage
          - a numpy array
          - a tuple of (frame, marker)
        where `marker` changes when a newer frame is available.
        If omitted, autofocus opens the first Toupcam directly for capture.
    min_step_size : int, optional
        Smallest step size before stopping. Defaults to one eighth of the
        initial step, with a floor of 1.
    max_iterations : int, optional
        Upper bound on hill-climb refinements.
    settle_s : float, optional
        Delay after each Z move before requesting the next frame.
    camera_timeout_s : float, optional
        Timeout while waiting for a frame.
    microscope_timeout_s : float, optional
        Timeout used only for the final positioning move or error recovery.
    frames_per_position : int, optional
        Number of fresh camera frames to score and average at each trial
        position.
    final_scan_radius_steps : int, optional
        Radius of the final symmetric scan around the best hill-climb point,
        in multiples of `min_step_size`.
    search_radius_steps : int, optional
        Radius of the symmetric coarse-to-fine search at each step size, in
        multiples of the current step size.
    emit_diagnostics : bool, optional
        When True, print focus scores and search decisions to the terminal.
    diagnostic_prefix : str, optional
        Prefix added to each diagnostic line.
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
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    frames_per_position = int(frames_per_position)
    if frames_per_position < 1:
        raise ValueError("frames_per_position must be at least 1.")

    final_scan_radius_steps = int(final_scan_radius_steps)
    if final_scan_radius_steps < 0:
        raise ValueError("final_scan_radius_steps must be non-negative.")
    search_radius_steps = int(search_radius_steps)
    if search_radius_steps < 1:
        raise ValueError("search_radius_steps must be at least 1.")

    camera_handle = None
    frame_capture = None
    marker = None
    start_z = olympus_microscope.get_z_position()
    current_z = int(start_z)

    def _diag(message):
        if emit_diagnostics:
            print(f"{diagnostic_prefix} {message}")

    try:
        if frame_getter is not None:
            camera_handle, frame_capture = _hill_make_live_stream_capture(frame_getter, camera_timeout_s)
        else:
            camera_handle, frame_capture = _hill_make_toupcam_capture(camera_timeout_s)

        _diag(
            "Starting hill-climb autofocus: "
            f"start_z={start_z}, initial_step={z_step_size}, min_step={min_step_size}, "
            f"frames_per_position={frames_per_position}, search_radius_steps={search_radius_steps}, "
            f"final_scan_radius_steps={final_scan_radius_steps}"
        )

        def _capture_metrics(label=None):
            nonlocal marker
            samples = []
            for idx in range(frames_per_position):
                frame, marker = frame_capture(after_marker=marker)
                measurement = _hill_measure_focus(frame)
                samples.append(measurement)
                label_text = f"{label} " if label else ""
                _diag(
                    f"{label_text}frame {idx + 1}/{frames_per_position} at z={current_z}: "
                    f"feature={measurement['feature']:.6g}, "
                    f"laplacian={measurement['laplacian']:.6g}, "
                    f"classical={measurement['classical']:.6g}"
                )
            metrics = _hill_average_metrics(samples)
            metrics["z"] = int(current_z)
            label_text = f"{label} " if label else ""
            _diag(
                f"{label_text}aggregate at z={current_z}: "
                f"feature={metrics['feature']:.6g}, "
                f"laplacian={metrics['laplacian']:.6g}, "
                f"classical={metrics['classical']:.6g}"
            )
            return metrics

        def _move_to(target_z):
            nonlocal current_z
            target_z = max(0, int(target_z))
            delta = target_z - int(current_z)
            _diag(f"Moving Z from {current_z} to {target_z} (delta={delta})")
            if delta > 0:
                olympus_microscope.move_z_near(delta)
            elif delta < 0:
                olympus_microscope.move_z_far(-delta)
            current_z = target_z
            olympus_microscope.wait_for_z_position(target_z, timeout_s=microscope_timeout_s)
            time.sleep(float(settle_s))
            _diag(f"Settled at z={target_z}")

        def _measure_at(target_z):
            if current_z != int(target_z):
                _move_to(int(target_z))
            metrics = _capture_metrics(label="sample")
            metrics["z"] = int(target_z)
            return metrics

        current = _capture_metrics(label="initial")
        best = dict(current)
        step = int(z_step_size)
        iterations = 0

        while step >= min_step_size and iterations < max_iterations:
            iterations += 1
            center_z = int(best["z"])
            candidate_positions = sorted({
                max(0, center_z + offset * step)
                for offset in range(-search_radius_steps, search_radius_steps + 1)
            })
            if not candidate_positions:
                break

            _diag(
                f"Iteration {iterations}: step={step}, center_z={center_z}, "
                f"candidates={candidate_positions}"
            )

            local_best = None
            for target_z in candidate_positions:
                metrics = _measure_at(int(target_z))
                if local_best is None:
                    local_best = dict(metrics)
                else:
                    preferred, reason = _hill_choose_preferred(
                        dict(metrics),
                        dict(local_best),
                        reference_z=center_z,
                    )
                    if preferred["z"] != local_best["z"]:
                        _diag(
                            f"Iteration {iterations}: preferring z={preferred['z']} "
                            f"over z={local_best['z']} by {reason}"
                        )
                        local_best = dict(preferred)

            if local_best is None:
                break

            best = dict(local_best)
            current = dict(local_best)
            _diag(
                f"Iteration {iterations} best: z={best['z']}, "
                f"feature={best['feature']:.6g}, "
                f"laplacian={best['laplacian']:.6g}, classical={best['classical']:.6g}, "
                f"feature_tol={_hill_feature_tolerance(best):.6g}, "
                f"lap_tol={_hill_laplacian_tolerance(best):.6g}, "
                f"classical_tol={_hill_classical_tolerance(best):.6g}"
            )

            next_step = max(0, step // 2)
            if next_step == step:
                next_step = step - 1
            step = next_step

        final_scan_step = max(1, int(min_step_size))
        if final_scan_radius_steps > 0:
            scan_positions = sorted({
                max(0, int(best["z"]) + offset * final_scan_step)
                for offset in range(-final_scan_radius_steps, final_scan_radius_steps + 1)
            })

            if scan_positions:
                _diag(
                    f"Final scan around z={best['z']} with step={final_scan_step}: "
                    f"positions={scan_positions}"
                )
                scan_best = None
                for target_z in scan_positions:
                    metrics = _measure_at(int(target_z))
                    if scan_best is None:
                        scan_best = dict(metrics)
                    else:
                        preferred, reason = _hill_choose_preferred(
                            dict(metrics),
                            dict(scan_best),
                            reference_z=int(best["z"]),
                        )
                        if preferred["z"] != scan_best["z"]:
                            _diag(
                                f"Final scan: preferring z={preferred['z']} "
                                f"over z={scan_best['z']} by {reason}"
                            )
                            scan_best = dict(preferred)

                if scan_best is not None:
                    best = dict(scan_best)
                    _diag(
                        f"Final scan best: z={best['z']}, "
                        f"feature={best['feature']:.6g}, "
                        f"laplacian={best['laplacian']:.6g}, classical={best['classical']:.6g}"
                    )

        if current_z != int(best["z"]):
            _move_to(int(best["z"]))

        olympus_microscope.wait_for_z_position(int(best["z"]), timeout_s=microscope_timeout_s)
        _diag(
            f"Autofocus finished at z={best['z']} with "
            f"feature={best['feature']:.6g}, "
            f"laplacian={best['laplacian']:.6g}, classical={best['classical']:.6g}"
        )
        return int(best["z"])

    except Exception:
        _diag(f"Autofocus failed. Returning to start_z={start_z}")
        try:
            olympus_microscope.move_z_absolute(start_z)
            olympus_microscope.wait_for_z_position(start_z, timeout_s=microscope_timeout_s)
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
