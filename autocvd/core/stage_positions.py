"""Coordinated Prior XY and crucible motion for sample loading and growth."""

from __future__ import annotations

import threading
import time

from autocvd.instruments import priorII, smart_motor
from autocvd.instruments import settings
from autocvd.instruments.settings import LOAD_xy_position, Z2_xy_center


POSITION_TARGETS = {"load": LOAD_xy_position, "growth": Z2_xy_center}
POSITION_POLL_INTERVAL_S = 0.5


def require_verified_z2_center():
    if Z2_xy_center[0] <= settings.PRIOR_X_MIN_OBSERVED:
        raise RuntimeError(
            f"Z2 center X={Z2_xy_center[0]} is at or beyond the reported -X limit "
            f"of {settings.PRIOR_X_MIN_OBSERVED}."
        )
    if not settings.Z2_CENTER_TRAVEL_VERIFIED:
        raise RuntimeError(
            f"Z2 center motion is disabled: X={Z2_xy_center[0]} has not been "
            f"verified against the reported -X limit {settings.PRIOR_X_MIN_OBSERVED}. "
            "Verify the center before enabling Z2_CENTER_TRAVEL_VERIFIED in settings.py."
        )


def _blocked_by_limit(limits, x, y, target_x, target_y):
    return (
        (target_x < x and limits & 0x02)
        or (target_x > x and limits & 0x01)
        or (target_y < y and limits & 0x08)
        or (target_y > y and limits & 0x04)
    )


def move_to_position(
    position: str,
    *,
    cancel_event: threading.Event | None = None,
    command_lock: threading.Lock | None = None,
    timeout_s: float = 120.0,
) -> dict:
    cancel_event = cancel_event or threading.Event()
    command_lock = command_lock or threading.Lock()
    if cancel_event.is_set():
        raise RuntimeError("Position move cancelled.")
    if str(position).lower() == "growth":
        require_verified_z2_center()
    try:
        return _move_to_position(
            position, cancel_event=cancel_event, command_lock=command_lock, timeout_s=timeout_s
        )
    except Exception as exc:
        if not cancel_event.is_set():
            stopped = stop_position_motion(cancel_event=cancel_event, command_lock=command_lock)
            if stopped["errors"]:
                raise RuntimeError(f"{exc}; stop errors: {'; '.join(stopped['errors'])}") from exc
        raise


def _move_to_position(
    position: str,
    *,
    cancel_event: threading.Event | None = None,
    command_lock: threading.Lock | None = None,
    timeout_s: float = 120.0,
) -> dict:
    """Start both axes, then verify Prior target and SmartMotor trajectory end."""
    position = str(position).lower()
    if position not in POSITION_TARGETS:
        raise ValueError("position must be 'load' or 'growth'")
    target_x, target_y = POSITION_TARGETS[position]
    motor_command = smart_motor.crucible_out if position == "load" else smart_motor.crucible_in

    priorII.set_standard_mode()
    priorII.wait_for_stage_idle(timeout_s=2.0)
    current_x, current_y = priorII.get_xy_position()
    limits = priorII.get_stage_limit_status()
    if _blocked_by_limit(limits, current_x, current_y, target_x, target_y):
        raise RuntimeError(
            f"Prior limit switch blocks {position} target ({target_x}, {target_y}) "
            f"from ({current_x}, {current_y}); LMT={limits:02X}."
        )
    with command_lock:
        if cancel_event.is_set():
            raise RuntimeError("Position move cancelled.")
        priorII.move_xy_absolute(target_x, target_y, timeout_s=5.0)
        if cancel_event.is_set():
            raise RuntimeError("Position move cancelled.")
        if position == "load":
            motor_command()

    deadline = time.monotonic() + float(timeout_s)
    saw_motor_motion = False
    motor_started = position == "load"
    stage_ready_samples = 0
    actual_x, actual_y = current_x, current_y
    while time.monotonic() < deadline:
        if cancel_event.is_set():
            raise RuntimeError("Position move cancelled.")
        actual_x, actual_y = priorII.get_xy_position()
        stage_at_target = (
            abs(actual_x - target_x) <= priorII.DEFAULT_POSITION_TOLERANCE
            and abs(actual_y - target_y) <= priorII.DEFAULT_POSITION_TOLERANCE
        )
        if not stage_at_target:
            limits = priorII.get_stage_limit_status()
            if _blocked_by_limit(limits, actual_x, actual_y, target_x, target_y):
                raise RuntimeError(
                    f"Prior hit a limit before {position} target ({target_x}, {target_y}): "
                    f"actual ({actual_x}, {actual_y}), LMT={limits:02X}."
                )
        stage_idle = priorII.get_stage_motion_status() == 0
        stage_ready_samples = stage_ready_samples + 1 if stage_at_target and stage_idle else 0
        if position == "growth" and not motor_started and stage_ready_samples >= 2:
            with command_lock:
                if cancel_event.is_set():
                    raise RuntimeError("Position move cancelled.")
                motor_command()
            motor_started = True
        if motor_started:
            motor_active = smart_motor.trajectory_in_progress()
            saw_motor_motion |= motor_active
            if stage_ready_samples >= 2 and saw_motor_motion and not motor_active:
                if cancel_event.is_set():
                    raise RuntimeError("Position move cancelled.")
                return {"position": position, "ready": True, "x": actual_x, "y": actual_y}
        time.sleep(POSITION_POLL_INTERVAL_S)
    raise TimeoutError(
        f"Position move to {position} did not complete: Prior=({actual_x}, {actual_y}), "
        f"SmartMotor motion observed={saw_motor_motion}."
    )


def stop_position_motion(*, cancel_event: threading.Event | None = None, command_lock: threading.Lock | None = None) -> dict:
    """Cancel queued commands and send controlled Prior and crucible stops."""
    if cancel_event is not None:
        cancel_event.set()
    lock = command_lock or threading.Lock()
    errors = []
    with lock:
        for name, stop in (("Prior", priorII.interrupt_stage_motion), ("crucible", smart_motor.crucible_off)):
            try:
                stop()
            except Exception as exc:
                errors.append(f"{name}: {exc}")
    return {"accepted": not errors, "errors": errors}
